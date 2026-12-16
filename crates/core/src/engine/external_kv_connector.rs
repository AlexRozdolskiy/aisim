// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Client of an external KV manager behind vLLM's KV-connector contract.
//!
//! One connection per attention-DP rank carries newline-delimited JSON. The
//! scheduler registers prompts, looks up external hits and leaves one step
//! per pass; the pass driver performs the step's loads before the modeled
//! forward and its saves after it.
//!
//! The client owns the call order: a pass may leave a step, `start_load`
//! sends it and `wait_for_save` ends it before the next pass. Any other
//! order, like any failed call, is an error that every later call returns.

use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

const PROTOCOL_VERSION: u32 = 1;
const WORKER_ERROR: &str = "worker error";
// Replies carry control metadata, never KV tensors. Count the newline too.
const MAX_REPLY_BYTES: usize = 64 * 1024;

/// Connection to the external KV manager's connector worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvConnectorConfig {
    /// Unix socket path. `{worker}` and `{dp_rank}` are replaced with the
    /// rank's identity; every rank needs its own socket.
    pub endpoint: String,
    /// Limit for one reply, which for a step covers all of its loads or saves.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

const fn default_timeout_ms() -> u64 {
    30_000
}

impl KvConnectorConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            !self.endpoint.is_empty(),
            "kv_connector.endpoint must be nonempty"
        );
        ensure!(
            self.timeout_ms > 0,
            "kv_connector.timeout_ms must be positive"
        );
        Ok(())
    }
}

/// A request admitted or resumed in this pass. `local + external` tokens are
/// computed before the pass and `scheduled` are computed by it.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub(crate) struct AdmittedStep {
    pub id: Uuid,
    pub local: usize,
    pub external: usize,
    pub scheduled: usize,
}

/// A prefill continued by this pass, after `computed` tokens.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RunningStep {
    pub id: Uuid,
    pub computed: usize,
    pub scheduled: usize,
}

#[derive(Debug, Default, Serialize)]
struct Step {
    new: Vec<AdmittedStep>,
    resumed: Vec<AdmittedStep>,
    running: Vec<RunningStep>,
    finished: Vec<Uuid>,
}

/// Where the connection is in a pass's `set_step`, `start_load`,
/// `wait_for_save` sequence.
enum Phase {
    Idle,
    StepPending(Step),
    Loaded,
}

#[derive(Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Message<'a> {
    Hello {
        v: u32,
        dp_rank: u32,
        block_size: usize,
    },
    Request {
        id: Uuid,
        tokens: &'a [u32],
    },
    Lookup {
        id: Uuid,
        local: usize,
        len: usize,
    },
    StartLoad {
        step: &'a Step,
    },
    WaitForSave,
    Close {
        finished: &'a [Uuid],
        /// The run's first failure, so that the worker reports a failed run.
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<&'a str>,
    },
}

#[derive(Deserialize)]
struct Reply {
    error: Option<String>,
    external: Option<usize>,
    /// The worker's protocol version, in its reply to `hello`.
    v: Option<u32>,
    /// In the reply to `start_load`: `false` when the step loads and saves
    /// nothing. A worker that does not say moves data.
    transfers: Option<bool>,
}

/// The reading half of a connection.
struct Replies {
    stream: BufReader<UnixStream>,
    reply_timeout: Duration,
    buffer: Vec<u8>,
}

struct Connection {
    /// Lent to a `start_load` or `wait_for_save` while it waits for its
    /// reply, so that the scheduler can register arrivals meanwhile.
    replies: Option<Replies>,
    writer: UnixStream,
    buffer: Vec<u8>,
    /// Requests registered during a load or save. The worker reads nothing
    /// until it has replied, so they are written after the reply, by
    /// [`KvConnector::flush_deferred`], instead of blocking on a full socket.
    deferred: Vec<u8>,
    /// Set from the start of a load or save until `flush_deferred`: the
    /// driver may see the reply later than it arrived, and for the driver
    /// the load or save lasts until then.
    deferring: bool,
    /// Whether the last started step moves KV data.
    transfers: bool,
    phase: Phase,
    finished: Vec<Uuid>,
    /// Unfinished requests the worker has seen in a step. Admitting one of
    /// them again resumes it; any other admission is new to the worker.
    told: FxHashSet<Uuid>,
    /// The first failure. Every later call returns it: after a lost message
    /// the worker's state no longer matches the scheduler's.
    error: Option<String>,
}

impl Connection {
    fn check(&self) -> Result<()> {
        match &self.error {
            Some(error) => bail!("kv_connector: {error}"),
            None => Ok(()),
        }
    }

    fn fail(&mut self, error: impl std::fmt::Display) -> anyhow::Error {
        let error = self.error.get_or_insert_with(|| error.to_string());
        anyhow!("kv_connector: {error}")
    }

    fn send(&mut self, message: &Message) -> Result<()> {
        self.check()?;
        self.write(message).map_err(|error| self.fail(error))
    }

    fn write(&mut self, message: &Message) -> Result<(), String> {
        self.buffer.clear();
        serde_json::to_writer(&mut self.buffer, message).expect("protocol messages serialize");
        self.buffer.push(b'\n');
        let Err(error) = self.writer.write_all(&self.buffer) else {
            return Ok(());
        };
        // A worker that fails on a message without a reply writes its reason
        // and closes, which is what breaks this write.
        Err(match self.read() {
            Err(reason) if reason.starts_with(WORKER_ERROR) => reason,
            _ => format!("send failed: {error}"),
        })
    }

    fn read(&mut self) -> Result<Reply, String> {
        match &mut self.replies {
            Some(replies) => replies.read(),
            None => Err("a load or save is waiting for its reply".to_string()),
        }
    }

    fn call(&mut self, message: &Message) -> Result<Reply> {
        if self.replies.is_none() {
            return Err(self.fail("a load or save is waiting for its reply"));
        }
        self.send(message)?;
        self.read().map_err(|error| self.fail(error))
    }
}

impl Replies {
    fn read(&mut self) -> Result<Reply, String> {
        self.buffer.clear();
        let started = Instant::now();
        loop {
            let remaining = self
                .reply_timeout
                .checked_sub(started.elapsed())
                .filter(|remaining| !remaining.is_zero())
                .ok_or_else(|| "no reply: reply deadline exceeded".to_string())?;
            if self.stream.buffer().is_empty() {
                self.stream
                    .get_ref()
                    .set_read_timeout(Some(remaining))
                    .map_err(|error| format!("no reply: {error}"))?;
            }
            let bytes = match self.stream.fill_buf() {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(format!("no reply: {error}")),
            };
            // Socket timeouts may round up; even a complete reply must arrive
            // within the original deadline rather than restart it per chunk.
            if started.elapsed() >= self.reply_timeout {
                return Err("no reply: reply deadline exceeded".to_string());
            }
            if bytes.is_empty() {
                // A reply cut off before its newline is not a reply.
                return Err("worker closed the connection".to_string());
            }
            let count = bytes
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(bytes.len(), |end| end + 1);
            // Check before extending: an unterminated frame must not grow the
            // reply buffer without bound. Leave any next frame in the reader.
            if self.buffer.len() + count > MAX_REPLY_BYTES {
                return Err(format!("reply exceeds {MAX_REPLY_BYTES} bytes"));
            }
            self.buffer.extend_from_slice(&bytes[..count]);
            self.stream.consume(count);
            if self.buffer.last() == Some(&b'\n') {
                break;
            }
        }
        match serde_json::from_slice::<Reply>(&self.buffer) {
            Ok(Reply {
                error: Some(error), ..
            }) => Err(format!("{WORKER_ERROR}: {error}")),
            Ok(reply) => Ok(reply),
            Err(error) => Err(format!("malformed reply: {error}")),
        }
    }
}

/// One rank's connection to the connector worker.
pub struct KvConnector(Mutex<Connection>);

impl KvConnector {
    /// Connect one rank to its own endpoint and announce its geometry.
    pub(crate) fn connect(
        config: &KvConnectorConfig,
        worker: u64,
        dp_rank: u32,
        block_size: usize,
    ) -> Result<Arc<Self>> {
        let endpoint = config
            .endpoint
            .replace("{worker}", &worker.to_string())
            .replace("{dp_rank}", &dp_rank.to_string());
        Self::open(
            UnixStream::connect(&endpoint)
                .with_context(|| format!("connecting kv_connector endpoint {endpoint}"))?,
            config.timeout_ms,
            dp_rank,
            block_size,
        )
        .with_context(|| format!("kv_connector endpoint {endpoint}"))
    }

    fn open(
        stream: UnixStream,
        timeout_ms: u64,
        dp_rank: u32,
        block_size: usize,
    ) -> Result<Arc<Self>> {
        let timeout = Some(Duration::from_millis(timeout_ms));
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;
        let mut connection = Connection {
            writer: stream.try_clone()?,
            replies: Some(Replies {
                stream: BufReader::new(stream),
                reply_timeout: Duration::from_millis(timeout_ms),
                buffer: Vec::new(),
            }),
            buffer: Vec::new(),
            deferred: Vec::new(),
            deferring: false,
            transfers: true,
            phase: Phase::Idle,
            finished: Vec::new(),
            told: FxHashSet::default(),
            error: None,
        };
        let hello = connection.call(&Message::Hello {
            v: PROTOCOL_VERSION,
            dp_rank,
            block_size,
        })?;
        ensure!(
            hello.v == Some(PROTOCOL_VERSION),
            "kv_connector: the worker speaks protocol version {}, this engine {PROTOCOL_VERSION}",
            hello.v.map_or("none".to_string(), |v| v.to_string()),
        );
        Ok(Arc::new(Self(Mutex::new(connection))))
    }

    fn connection(&self) -> MutexGuard<'_, Connection> {
        self.0.lock().unwrap()
    }

    /// Send `message` and wait for its reply without holding the connection:
    /// a load or save takes real time, and the scheduler registers requests
    /// that arrive meanwhile.
    fn call_unlocked(
        &self,
        mut connection: MutexGuard<'_, Connection>,
        message: &Message,
    ) -> Result<Reply> {
        connection.send(message)?;
        let Some(mut replies) = connection.replies.take() else {
            return Err(connection.fail("a load or save is waiting for its reply"));
        };
        connection.deferring = true;
        drop(connection);
        let reply = replies.read();
        let mut connection = self.connection();
        connection.replies = Some(replies);
        let reply = reply.map_err(|error| connection.fail(error))?;
        // A run that failed meanwhile has closed the session.
        connection.check()?;
        Ok(reply)
    }

    /// Write the requests registered during a load or save. A driver that
    /// ran it off its loop calls this once the run has reached the reply: a
    /// run that ends before the reply then writes none of them.
    pub(crate) fn flush_deferred(&self) -> Result<()> {
        let mut connection = self.connection();
        connection.check()?;
        connection.deferring = false;
        let deferred = std::mem::take(&mut connection.deferred);
        connection
            .writer
            .write_all(&deferred)
            .map_err(|error| connection.fail(format!("send failed: {error}")))
    }

    /// Hold back the requests registered from now on, until
    /// [`Self::flush_deferred`]. A driver calls this when it hands a load or
    /// save to another thread: for the driver the call is in flight at once.
    pub(crate) fn defer(&self) {
        self.connection().deferring = true;
    }

    /// Whether the step [`Self::start_load`] last started moves KV data. A
    /// step that moves none blocks its worker for neither loads nor saves.
    pub fn step_transfers(&self) -> bool {
        self.connection().transfers
    }

    /// Whether the pass left a step. Reads no socket, so a driver can skip
    /// its blocking calls on a pass without one; fails after any failure.
    pub fn has_step(&self) -> Result<bool> {
        let connection = self.connection();
        connection.check()?;
        Ok(matches!(connection.phase, Phase::StepPending(_)))
    }

    /// Send the pass's step and wait until every load has finished. Returns
    /// `false` when the pass left no step. Call once per pass, before the
    /// modeled forward.
    pub fn start_load(&self) -> Result<bool> {
        let started = self.start_load_deferring()?;
        self.flush_deferred()?;
        Ok(started)
    }

    /// As [`Self::start_load`], for a driver that runs it off its loop and
    /// sees it return later: the requests registered until then wait for
    /// [`Self::flush_deferred`].
    pub(crate) fn start_load_deferring(&self) -> Result<bool> {
        let mut connection = self.connection();
        connection.check()?;
        match std::mem::replace(&mut connection.phase, Phase::Loaded) {
            Phase::Idle => {
                connection.phase = Phase::Idle;
                Ok(false)
            }
            Phase::StepPending(step) => {
                let reply = self.call_unlocked(connection, &Message::StartLoad { step: &step })?;
                self.connection().transfers = reply.transfers.unwrap_or(true);
                Ok(true)
            }
            Phase::Loaded => Err(connection.fail("start_load twice for one step")),
        }
    }

    /// Wait until every save of the started step has finished. Call after the
    /// modeled forward, only when [`Self::start_load`] returned `true`.
    pub fn wait_for_save(&self) -> Result<()> {
        self.wait_for_save_deferring()?;
        self.flush_deferred()
    }

    /// As [`Self::wait_for_save`], with the requests registered meanwhile
    /// left for [`Self::flush_deferred`].
    pub(crate) fn wait_for_save_deferring(&self) -> Result<()> {
        let mut connection = self.connection();
        connection.check()?;
        if !matches!(connection.phase, Phase::Loaded) {
            return Err(connection.fail("wait_for_save without a load"));
        }
        self.call_unlocked(connection, &Message::WaitForSave)?;
        self.connection().phase = Phase::Idle;
        Ok(())
    }

    /// Report the remaining finished requests and end the session. A step
    /// that was not loaded and saved is an error. After any failure the
    /// worker is still sent `close`, with the failure, and the failure is
    /// returned.
    pub fn close(&self) -> Result<()> {
        self.close_with(None)
    }

    /// End the session of a run that failed with `error`, which the worker
    /// is told unless this session failed itself.
    pub fn close_failed(&self, error: &str) {
        // The session now reports `error` or its own, which the caller has.
        let _ = self.close_with(Some(error));
    }

    fn close_with(&self, run_error: Option<&str>) -> Result<()> {
        let mut connection = self.connection();
        if let Some(error) = run_error {
            connection.fail(error);
        }
        if connection.error.is_none() && !matches!(connection.phase, Phase::Idle) {
            connection.fail("close with an unconsumed step");
        }
        let finished = std::mem::take(&mut connection.finished);
        let error = connection.error.clone();
        let message = Message::Close {
            finished: &finished,
            error: error.as_deref(),
        };
        let told = connection.write(&message).and_then(|()| match run_error {
            // The run has failed: do not wait on a worker that may be why.
            Some(_) => Ok(()),
            None => connection.read().map(drop),
        });
        connection.check()?;
        told.map_err(|error| connection.fail(error))
    }

    /// Give the worker a request's prompt before its first lookup.
    pub(crate) fn register(&self, id: Uuid, tokens: &[u32]) -> Result<()> {
        let mut connection = self.connection();
        // Async completion can remove a request from the scheduler's live map
        // before its deferred KV release ends the worker's ownership of its ID,
        // and the worker hears of that release only in the next step.
        // Reject reuse before sending anything, without poisoning the session.
        let release_pending = matches!(
            &connection.phase,
            Phase::StepPending(step) if step.finished.contains(&id)
        );
        ensure!(
            !connection.told.contains(&id)
                && !connection.finished.contains(&id)
                && !release_pending,
            "request {id} is already active in the KV connector"
        );
        let message = Message::Request { id, tokens };
        if connection.deferring {
            serde_json::to_writer(&mut connection.deferred, &message)
                .expect("protocol messages serialize");
            connection.deferred.push(b'\n');
            return Ok(());
        }
        // A failure stays in the connection and fails the next call, as a
        // failed write of a deferred request fails its load or save.
        let _ = connection.send(&message);
        Ok(())
    }

    /// Tokens the external manager can load after `local` of the request's
    /// `len` known tokens.
    pub(crate) fn lookup(&self, id: Uuid, local: usize, len: usize) -> Result<usize> {
        let mut connection = self.connection();
        match connection
            .call(&Message::Lookup { id, local, len })?
            .external
        {
            Some(external) => Ok(external),
            None => Err(connection.fail("lookup reply has no external token count")),
        }
    }

    /// End a pass's scheduling: leave its step for [`Self::start_load`], or
    /// none when it admitted nothing and continued no prefill. Fails when the
    /// previous step was not loaded and saved. An admitted request is resumed
    /// when the worker saw it in an earlier step and new otherwise. The step
    /// carries the requests finished before the pass, so call this before the
    /// pass's own completions are reported: their saves belong to this step.
    pub(crate) fn set_step(
        &self,
        admitted: Vec<AdmittedStep>,
        running: Vec<RunningStep>,
    ) -> Result<bool> {
        let mut connection = self.connection();
        connection.check()?;
        match connection.phase {
            Phase::Idle => {}
            Phase::StepPending(_) => {
                return Err(connection.fail("set_step while the previous step is pending"));
            }
            Phase::Loaded => {
                return Err(
                    connection.fail("set_step while the previous step is loaded and not saved")
                );
            }
        }
        if admitted.is_empty() && running.is_empty() {
            return Ok(false);
        }
        let mut step = Step {
            running,
            finished: std::mem::take(&mut connection.finished),
            ..Step::default()
        };
        for admitted in admitted {
            if connection.told.insert(admitted.id) {
                step.new.push(admitted);
            } else {
                step.resumed.push(admitted);
            }
        }
        connection.phase = Phase::StepPending(step);
        Ok(true)
    }

    /// Queue a finished, cancelled or rejected request for the next step.
    pub(crate) fn finished(&self, id: Uuid) {
        let mut connection = self.connection();
        connection.told.remove(&id);
        connection.finished.push(id);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::thread::JoinHandle;

    use serde_json::{Value, json};

    use super::*;

    /// The reply that accepts a message.
    pub(crate) fn ok() -> Value {
        json!({"ok": true, "v": PROTOCOL_VERSION})
    }

    /// Serve one worker session on `server`: answer each message that expects
    /// a reply with `reply(message)` and return every message received at
    /// EOF. Like the worker, report an error for any message and then leave.
    pub(crate) fn serve(
        server: UnixStream,
        mut reply: impl FnMut(&Value) -> Option<Value>,
    ) -> Vec<Value> {
        serve_raw(server, move |message, writer| {
            let answer = reply(message);
            let failed = answer
                .as_ref()
                .is_some_and(|answer| answer["error"].is_string());
            let expects_reply = message["op"] != "request";
            match answer {
                // The client may have given up on this reply and left.
                Some(answer) if expects_reply || failed => {
                    writeln!(writer, "{answer}").is_ok() && !failed
                }
                Some(_) => true,
                None => false,
            }
        })
    }

    fn serve_raw(
        server: UnixStream,
        mut reply: impl FnMut(&Value, &mut UnixStream) -> bool,
    ) -> Vec<Value> {
        let mut writer = server.try_clone().unwrap();
        let mut received = Vec::new();
        for line in BufReader::new(server).lines() {
            let Ok(line) = line else { break };
            let message: Value = serde_json::from_str(&line).unwrap();
            let keep_reading = reply(&message, &mut writer);
            received.push(message);
            if !keep_reading {
                break;
            }
        }
        received
    }

    /// A worker listening on `socket` whose manager holds nothing: every
    /// lookup misses and every other message is accepted.
    pub(crate) fn empty_worker(socket: &std::path::Path) -> JoinHandle<Vec<Value>> {
        let listener = std::os::unix::net::UnixListener::bind(socket).unwrap();
        std::thread::spawn(move || {
            serve(listener.accept().unwrap().0, |message| {
                Some(if message["op"] == "lookup" {
                    json!({"external": 0})
                } else {
                    ok()
                })
            })
        })
    }

    /// A connector whose peer is [`serve`] with `reply`.
    pub(crate) fn scripted(
        timeout_ms: u64,
        reply: impl FnMut(&Value) -> Option<Value> + Send + 'static,
    ) -> (Result<Arc<KvConnector>>, JoinHandle<Vec<Value>>) {
        let (client, server) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || serve(server, reply));
        (KvConnector::open(client, timeout_ms, 1, 4), worker)
    }

    fn scripted_raw(
        timeout_ms: u64,
        reply: impl FnMut(&Value, &mut UnixStream) -> bool + Send + 'static,
    ) -> (Result<Arc<KvConnector>>, JoinHandle<Vec<Value>>) {
        let (client, server) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || serve_raw(server, reply));
        (KvConnector::open(client, timeout_ms, 1, 4), worker)
    }

    /// A worker that reports `external(id)` loadable tokens for every lookup.
    pub(crate) fn worker(
        mut external: impl FnMut(&Value) -> usize + Send + 'static,
    ) -> (Arc<KvConnector>, JoinHandle<Vec<Value>>) {
        let (connector, worker) = scripted(30_000, move |message| {
            Some(if message["op"] == "lookup" {
                json!({"external": external(message)})
            } else {
                ok()
            })
        });
        (connector.unwrap(), worker)
    }

    fn assert_failure_retained(connector: &KvConnector, first: &str) {
        for result in [
            connector.lookup(Uuid::from_u128(1), 0, 8).map(drop),
            connector.set_step(Vec::new(), Vec::new()).map(drop),
            connector.has_step().map(drop),
            connector.start_load().map(drop),
            connector.wait_for_save(),
            connector.close(),
        ] {
            assert_eq!(result.unwrap_err().to_string(), first);
        }
    }

    #[test]
    fn a_reply_at_the_size_limit_is_accepted() {
        let (connector, peer) = scripted_raw(1_000, |_, writer| {
            let mut reply = b"{\"v\":1,\"external\":0}".to_vec();
            // The protocol's 64 KiB limit includes the terminating newline.
            reply.resize(64 * 1024 - 1, b' ');
            reply.push(b'\n');
            writer.write_all(&reply).is_ok()
        });
        let connector = connector.unwrap();
        assert_eq!(connector.lookup(Uuid::from_u128(1), 0, 8).unwrap(), 0);
        connector.close().unwrap();
        drop(connector);
        assert_eq!(peer.join().unwrap().len(), 3);
    }

    #[test]
    fn an_oversized_reply_fails_with_or_without_a_newline() {
        for terminated in [false, true] {
            let (connector, peer) = scripted_raw(1_000, move |message, writer| {
                if message["op"] == "lookup" {
                    let mut reply = b"{\"external\":0}".to_vec();
                    reply.resize(64 * 1024, b' ');
                    reply.push(if terminated { b'\n' } else { b' ' });
                    writer.write_all(&reply).is_ok()
                } else {
                    writeln!(writer, "{{\"v\":1}}").is_ok()
                }
            });
            let connector = connector.unwrap();
            let error = connector
                .lookup(Uuid::from_u128(1), 0, 8)
                .unwrap_err()
                .to_string();
            assert!(error.contains("reply exceeds"), "{error}");
            assert!(
                connector
                    .connection()
                    .replies
                    .as_ref()
                    .unwrap()
                    .buffer
                    .len()
                    <= 64 * 1024
            );
            assert_failure_retained(&connector, &error);
            drop(connector);
            let received = peer.join().unwrap();
            assert_eq!(received.len(), 3);
            assert_eq!(received[2]["op"], "close");
            assert_eq!(
                received[2]["error"],
                error.trim_start_matches("kv_connector: ")
            );
        }
    }

    #[test]
    fn a_fragmented_reply_within_the_deadline_succeeds() {
        let (connector, peer) = scripted_raw(1_000, |_, writer| {
            if writer.write_all(b"{\"v\":1,").is_err() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
            writer.write_all(b"\"external\":0}\n").is_ok()
        });
        let connector = connector.unwrap();
        assert_eq!(connector.lookup(Uuid::from_u128(1), 0, 8).unwrap(), 0);
        connector.set_step(admitted(), Vec::new()).unwrap();
        assert!(connector.start_load().unwrap());
        connector.wait_for_save().unwrap();
        connector.close().unwrap();
        drop(connector);
        assert_eq!(peer.join().unwrap().len(), 5);
    }

    #[test]
    fn a_trickling_reply_cannot_extend_the_load_or_save_deadline() {
        for op in ["start_load", "wait_for_save"] {
            let (stop, stopped) = std::sync::mpsc::channel();
            let (connector, peer) = scripted_raw(250, move |message, writer| {
                if message["op"] == op {
                    // Each chunk arrives well within the socket timeout, but
                    // the complete reply would take at least one second.
                    for _ in 0..40 {
                        if writer.write_all(b" ").is_err() {
                            return false;
                        }
                        if stopped.recv_timeout(Duration::from_millis(25)).is_ok() {
                            break;
                        }
                    }
                }
                writeln!(writer, "{{\"v\":1}}").is_ok()
            });
            let connector = connector.unwrap();
            connector.set_step(admitted(), Vec::new()).unwrap();
            if op == "wait_for_save" {
                connector.start_load().unwrap();
            }
            let started = std::time::Instant::now();
            let result = if op == "start_load" {
                connector.start_load().map(drop)
            } else {
                connector.wait_for_save()
            };
            let elapsed = started.elapsed();
            stop.send(()).ok();
            let error = result.unwrap_err().to_string();
            assert!(error.contains("no reply"), "{op}: {error}");
            assert!(elapsed < Duration::from_millis(750), "{op}: {elapsed:?}");
            assert_failure_retained(&connector, &error);
            drop(connector);
            let received = peer.join().unwrap();
            assert_eq!(received.last().unwrap()["op"], "close");
        }
    }

    #[test]
    fn the_first_failure_fails_the_lookup_and_every_later_call() {
        type Script = fn(&Value) -> Option<Value>;
        const OK: fn() -> Value = || json!({"ok": true, "v": PROTOCOL_VERSION});
        let cases: [(&str, Script); 4] = [
            ("worker error: no such request", |message| {
                Some(if message["op"] == "lookup" {
                    json!({"error": "no such request"})
                } else {
                    OK()
                })
            }),
            // Reported for a message without a reply: the worker has left
            // before the lookup, whose write fails.
            ("worker error: bad prompt", |message| {
                Some(if message["op"] == "request" {
                    json!({"error": "bad prompt"})
                } else {
                    OK()
                })
            }),
            ("no external token count", |_| Some(OK())),
            ("worker closed the connection", |message| {
                (message["op"] != "lookup").then(OK)
            }),
        ];
        for (expected, script) in cases {
            let (connector, peer) = scripted(30_000, script);
            let connector = connector.unwrap();
            connector.register(Uuid::from_u128(1), &[7; 8]).unwrap();
            while expected.ends_with("bad prompt") && !peer.is_finished() {
                std::thread::yield_now();
            }
            for result in [
                connector.lookup(Uuid::from_u128(1), 0, 8).map(drop),
                connector.set_step(Vec::new(), Vec::new()).map(drop),
                connector.has_step().map(drop),
                connector.start_load().map(drop),
                connector.wait_for_save(),
                connector.close(),
            ] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(expected), "{expected:?} not in {error:?}");
            }
            drop(connector);
            // Only `close` follows the failure on the wire, where the worker
            // still reads: hello, request, lookup, close.
            let received = peer.join().unwrap();
            let ops: Vec<_> = received[3.min(received.len())..]
                .iter()
                .map(|message| message["op"].as_str().unwrap())
                .collect();
            assert!(ops.is_empty() || ops == ["close"], "{expected}: {ops:?}");
        }

        // A hello the worker rejects, and a worker of another version.
        for (reply, expected) in [
            (json!({"error": "version 1 only"}), "version 1 only"),
            (json!({"ok": true, "v": 2}), "protocol version 2"),
        ] {
            let (rejected, _) = scripted(30_000, move |_| Some(reply.clone()));
            let error = format!("{:#}", rejected.err().unwrap());
            assert!(error.contains(expected), "{error}");
        }
    }

    /// One new admission of request 1.
    fn admitted() -> Vec<AdmittedStep> {
        let (id, local, external, scheduled) = (Uuid::from_u128(1), 0, 0, 4);
        vec![AdmittedStep {
            id,
            local,
            external,
            scheduled,
        }]
    }

    #[test]
    fn a_request_registered_during_a_load_does_not_wait_for_the_worker_to_read_it() {
        // The worker reads its next message once it has replied to the load.
        let replied = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (connector, peer) = scripted(30_000, {
            let replied = Arc::clone(&replied);
            move |message| {
                if message["op"] == "start_load" {
                    std::thread::sleep(Duration::from_millis(300));
                    replied.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                Some(ok())
            }
        });
        let connector = connector.unwrap();
        connector.set_step(admitted(), Vec::new()).unwrap();
        let load = {
            let connector = Arc::clone(&connector);
            std::thread::spawn(move || connector.start_load())
        };
        while connector.connection().replies.is_some() {
            std::thread::yield_now();
        }

        // Most of a megabyte of prompt: more than the socket holds unread.
        let prompt = vec![1_000_000; 100_000];
        connector.register(Uuid::from_u128(2), &prompt).unwrap();
        assert!(!replied.load(std::sync::atomic::Ordering::SeqCst));

        assert!(load.join().unwrap().unwrap());
        connector.wait_for_save().unwrap();
        connector.close().unwrap();
        drop(connector);
        let ops = peer.join().unwrap();
        let ops = ops.iter().map(|message| message["op"].as_str().unwrap());
        assert_eq!(
            ops.collect::<Vec<_>>(),
            ["hello", "start_load", "request", "wait_for_save", "close"]
        );
    }

    #[test]
    fn a_call_out_of_order_fails_the_run_and_close_still_reaches_the_worker() {
        type Calls = fn(&KvConnector, Vec<AdmittedStep>) -> Result<()>;
        let cases: [(&str, Calls); 5] = [
            ("set_step while the previous step is pending", |c, step| {
                c.set_step(step, Vec::new()).map(drop)
            }),
            (
                "set_step while the previous step is loaded and not saved",
                |c, step| {
                    c.start_load()?;
                    c.set_step(step, Vec::new()).map(drop)
                },
            ),
            ("start_load twice for one step", |c, _| {
                c.start_load()?;
                c.start_load().map(drop)
            }),
            ("wait_for_save without a load", |c, _| c.wait_for_save()),
            ("close with an unconsumed step", |c, _| c.close()),
        ];
        for (expected, calls) in cases {
            let (connector, peer) = worker(|_| 0);
            connector.set_step(admitted(), Vec::new()).unwrap();
            // The failure is returned by the call, by a later call, and by
            // `close`, which the worker still receives.
            for result in [
                calls(&connector, admitted()),
                connector.has_step().map(drop),
                connector.close(),
            ] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(expected), "{expected:?} not in {error:?}");
            }
            drop(connector);
            let received = peer.join().unwrap();
            let close = received.last().unwrap();
            assert_eq!(
                (&close["op"], &close["error"]),
                (&json!("close"), &json!(expected))
            );
        }
    }

    #[test]
    fn a_pending_step_keeps_finished_request_ids_reserved_until_load() {
        let (connector, peer) = worker(|_| 0);
        let id = Uuid::from_u128(1);
        let next = Uuid::from_u128(2);
        connector.register(id, &[7; 8]).unwrap();
        connector.finished(id);
        connector
            .set_step(
                vec![AdmittedStep {
                    id: next,
                    local: 0,
                    external: 0,
                    scheduled: 1,
                }],
                Vec::new(),
            )
            .unwrap();
        assert!(connector.register(id, &[8; 8]).is_err());
        assert!(connector.start_load().unwrap());
        connector.wait_for_save().unwrap();
        // The rejected command did not poison the connection; reuse is safe
        // once the worker has acknowledged the step carrying the release.
        connector.register(id, &[9; 8]).unwrap();
        connector.close().unwrap();
        drop(connector);
        let received = peer.join().unwrap();
        let requests: Vec<_> = received
            .iter()
            .filter(|message| message["op"] == "request")
            .map(|message| message["tokens"].clone())
            .collect();
        assert_eq!(requests, [json!(vec![7; 8]), json!(vec![9; 8])]);
        assert_eq!(received[2]["step"]["finished"], json!([id]));
    }

    #[test]
    fn an_admission_is_resumed_until_the_request_finishes() {
        let (connector, peer) = worker(|_| 0);
        let id = Uuid::from_u128(1);
        // Admitted, admitted again, finished, admitted under the same ID.
        for finished in [false, false, true] {
            if finished {
                connector.finished(id);
                // The worker owns the ID until the next step tells it.
                assert!(connector.register(id, &[7; 8]).is_err());
            }
            connector.set_step(admitted(), Vec::new()).unwrap();
            connector.start_load().unwrap();
            connector.wait_for_save().unwrap();
        }
        drop(connector);
        let counts: Vec<_> = peer
            .join()
            .unwrap()
            .iter()
            .filter(|message| message["op"] == "start_load")
            .map(|message| {
                let count = |name| message["step"][name].as_array().unwrap().len();
                (count("new"), count("resumed"))
            })
            .collect();
        assert_eq!(counts, [(1, 0), (0, 1), (1, 0)]);
    }
}
