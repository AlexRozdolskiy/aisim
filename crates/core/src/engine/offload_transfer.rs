// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Max-min fair byte service shared by offload tiers and the P/D handoff.
//!
//! Each owner keeps its own instance and budgets. Callers resolve bandwidth,
//! first-byte readiness and job IDs; this module only advances bytes through
//! virtual time. A job draws from up to two links, each a budget shared by the
//! moving jobs that name it in the same slot and direction: an offload tier
//! uses its client's link and the pool's link, the P/D handoff its source and
//! destination ranks' links. Rates are max-min fair: the most constrained
//! link's jobs get equal shares, and capacity they leave unused on their other
//! link goes to that link's remaining jobs. Jobs waiting for their first byte
//! consume no bandwidth, and admission, completion or cancellation reflows
//! service.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rustc_hash::FxHashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Direction {
    Read,
    Write,
}

/// Decimal GB/s to bytes per millisecond. Zero removes the limit.
pub(crate) fn bytes_per_ms(gbps: f64) -> f64 {
    if gbps == 0.0 {
        f64::INFINITY
    } else {
        gbps * 1e6
    }
}

/// One bandwidth budget in bytes per millisecond. An infinite rate is no limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Link {
    pub(crate) id: u64,
    pub(crate) rate: f64,
}

impl Link {
    pub(crate) const UNLIMITED: Self = Self {
        id: 0,
        rate: f64::INFINITY,
    };
}

pub(crate) struct Job {
    pub(crate) id: u64,
    pub(crate) direction: Direction,
    /// First-byte time; the job moves no bytes before it.
    pub(crate) ready: f64,
    pub(crate) bytes: f64,
    /// Budgets by slot. Jobs naming one link ID in one slot and direction
    /// share it, and all of them must give it the same rate.
    pub(crate) links: [Link; 2],
}

/// Above this many links, progressive filling keeps a heap of shares.
const SCAN_BUDGETS: usize = 32;

/// Minimum class count before compacting retired classes out of `Classes`.
const COMPACT_MIN_CLASSES: usize = 64;

struct Budget {
    remaining: f64,
    /// Jobs not fixed yet.
    active: usize,
    /// Classes naming it.
    classes: usize,
}

impl Budget {
    fn share(&self) -> f64 {
        self.remaining.max(0.0) / self.active as f64
    }
}

/// A budget's equal share when it was queued. The heap pops the smallest
/// share first and, among equal shares, the first-seen budget.
#[derive(PartialEq)]
struct Bottleneck {
    share: f64,
    budget: usize,
}

impl Eq for Bottleneck {}

impl Ord for Bottleneck {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .share
            .total_cmp(&self.share)
            .then_with(|| other.budget.cmp(&self.budget))
    }
}

impl PartialOrd for Bottleneck {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The jobs at one rate. They drain alike, so the one with the fewest bytes
/// left stays first and is the first of them to finish.
struct RateGroup {
    rate: f64,
    /// Fewest bytes left among the group's jobs.
    least: f64,
}

// A group must take its first job's arithmetic to match it bit for bit, so
// jobs and groups both use these two.

/// When `bytes` moving at `rate` from `now` are done.
fn finish(now: f64, bytes: f64, rate: f64) -> f64 {
    now + bytes / rate
}

/// Bytes left after `elapsed` at `rate`.
fn drain(bytes: f64, elapsed: f64, rate: f64) -> f64 {
    (bytes - elapsed * rate).max(0.0)
}

/// Jobs that name the same finite links in the same direction. They hold the
/// same budgets, so a refill gives them one rate.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Class {
    direction: Direction,
    /// Each finite link's ID and rate bits; an unlimited link has no ID.
    links: [(u64, u64); 2],
}

impl Class {
    fn of(job: &Job) -> Self {
        Self {
            direction: job.direction,
            links: job.links.map(|link| {
                if link.rate.is_infinite() {
                    (0, f64::INFINITY.to_bits())
                } else {
                    (link.id, link.rate.to_bits())
                }
            }),
        }
    }
}

/// The class of each moving job.
#[derive(Default)]
struct Classes {
    /// Number of each class seen since the last reset or compaction.
    numbers: FxHashMap<Class, usize>,
    /// Classes by number.
    numbered: Vec<Class>,
    /// Class number of each moving job, in the jobs' order.
    of_job: Vec<usize>,
}

impl Classes {
    fn should_compact(&self, live: usize) -> bool {
        self.numbered.len() > live.max(COMPACT_MIN_CLASSES).saturating_mul(2)
    }

    /// Drop classes no moving job belongs to and renumber the rest densely,
    /// preserving the order of each class's first job.
    fn compact(&mut self, remap: &mut Vec<usize>) {
        remap.clear();
        remap.resize(self.numbered.len(), usize::MAX);
        let mut live = 0;
        for class in &mut self.of_job {
            let old = *class;
            let new = &mut remap[old];
            if *new == usize::MAX {
                *new = live;
                live += 1;
            }
            *class = *new;
        }
        self.numbers.clear();
        for (old, &new) in remap.iter().enumerate() {
            if new != usize::MAX {
                self.numbers.insert(self.numbered[old], new);
            }
        }
        debug_assert_eq!(self.numbers.len(), live);
        self.numbered.truncate(live);
        for (&class, &new) in &self.numbers {
            self.numbered[new] = class;
        }
    }

    /// Record the class of a job that starts moving as the `index`th of them.
    fn start(&mut self, index: usize, job: &Job, remap: &mut Vec<usize>) {
        if self.of_job.is_empty() {
            // No number is in use, so the classes seen so far can go.
            self.numbers.clear();
            self.numbered.clear();
        } else if self.should_compact(self.of_job.len()) {
            self.compact(remap);
        }
        let class = Class::of(job);
        let number = *self.numbers.entry(class).or_insert_with(|| {
            self.numbered.push(class);
            self.numbered.len() - 1
        });
        self.of_job.insert(index, number);
    }
}

/// One class in one refill.
#[derive(Clone, Copy, Default)]
struct ClassState {
    /// Its moving jobs; zero unless the refill has seen one.
    jobs: usize,
    budgets: [Option<usize>; 2],
    fixed: bool,
    rate: f64,
    /// Rate group of its jobs, once the first of them has joined one.
    group: Option<usize>,
}

/// Buffers the rate refresh reuses across events. Apart from `classes`, and
/// `present` tracking the `states` entries whose `jobs` need zeroing on the
/// next fill, no state survives a call.
#[derive(Default)]
struct RateScratch {
    /// Kept in step with the moving jobs by their owner.
    classes: Classes,
    index: FxHashMap<(usize, u64, Direction), usize>,
    budgets: Vec<Budget>,
    /// By class number; a refill sets the states of the `present` classes.
    /// Never shrinks so `present` stays in bounds after `classes` resets or
    /// compacts.
    states: Vec<ClassState>,
    /// Classes with a moving job, in the order of their first jobs.
    present: Vec<usize>,
    /// Classes of each budget, contiguous from `member_starts[budget]`.
    member_starts: Vec<usize>,
    members: Vec<usize>,
    cursor: Vec<usize>,
    bottlenecks: BinaryHeap<Bottleneck>,
    /// Group of each positive rate, by its bits.
    group_of_rate: FxHashMap<u64, usize>,
}

impl RateScratch {
    fn start_job(&mut self, index: usize, job: &Job) {
        self.classes.start(index, job, &mut self.cursor);
    }
}

/// Max-min fair rate of every job at `now`, in job order; waiters get zero.
#[cfg(test)]
fn fair_rates(jobs: &[Job], now: f64) -> Vec<f64> {
    let mut scratch = RateScratch::default();
    for job in jobs.iter().filter(|job| job.ready <= now) {
        let index = scratch.classes.of_job.len();
        scratch.start_job(index, job);
    }
    fill_rates(&mut scratch);
    let mut moving = scratch.classes.of_job.iter();
    jobs.iter()
        .map(|job| {
            if job.ready <= now {
                scratch.states[*moving.next().expect("every moving job has a class")].rate
            } else {
                0.0
            }
        })
        .collect()
}

/// Set the max-min fair rate of every class with a moving job.
///
/// Progressive filling: repeatedly fix the jobs of the link with the smallest
/// equal share, then charge their rate to their other link. Rates depend only
/// on the moving jobs, so they stay exact until that set changes. A class is
/// filled as its jobs would be one by one: links are numbered in the order the
/// jobs first name them, and each job charges its own share.
fn fill_rates(scratch: &mut RateScratch) {
    let RateScratch {
        classes,
        index,
        budgets,
        states,
        present,
        member_starts,
        members,
        cursor,
        bottlenecks,
        ..
    } = scratch;
    for class in present.drain(..) {
        states[class].jobs = 0;
    }
    if states.len() < classes.numbered.len() {
        states.resize(classes.numbered.len(), ClassState::default());
    }
    for &class in &classes.of_job {
        let state = &mut states[class];
        if state.jobs == 0 {
            present.push(class);
        }
        state.jobs += 1;
    }
    if classes.should_compact(present.len()) {
        for class in present.drain(..) {
            states[class].jobs = 0;
        }
        classes.compact(cursor);
        for &class in &classes.of_job {
            let state = &mut states[class];
            if state.jobs == 0 {
                present.push(class);
            }
            state.jobs += 1;
        }
    }
    index.clear();
    budgets.clear();
    let mut coupled = false;
    for &class in present.iter() {
        let Class { direction, links } = classes.numbered[class];
        let state = &mut states[class];
        let mut own = [None; 2];
        for (slot, (id, rate)) in links.into_iter().enumerate() {
            let rate = f64::from_bits(rate);
            if rate.is_infinite() {
                continue;
            }
            let budget = *index.entry((slot, id, direction)).or_insert_with(|| {
                budgets.push(Budget {
                    remaining: rate,
                    active: 0,
                    classes: 0,
                });
                budgets.len() - 1
            });
            debug_assert_eq!(budgets[budget].remaining, rate);
            budgets[budget].active += state.jobs;
            budgets[budget].classes += 1;
            own[slot] = Some(budget);
        }
        coupled |= own.iter().all(Option::is_some);
        *state = ClassState {
            jobs: state.jobs,
            budgets: own,
            fixed: false,
            rate: f64::INFINITY,
            group: None,
        };
    }
    if !coupled {
        // No job spans two finite links, so every link is its own bottleneck.
        for &class in present.iter() {
            let state = &mut states[class];
            if let Some(budget) = state.budgets.iter().flatten().next() {
                let budget = &budgets[*budget];
                state.rate = budget.remaining / budget.active as f64;
            }
        }
        return;
    }
    member_starts.clear();
    let mut start = 0;
    for budget in budgets.iter() {
        member_starts.push(start);
        start += budget.classes;
    }
    members.clear();
    members.resize(start, 0);
    cursor.clone_from(member_starts);
    for &class in present.iter() {
        for &budget in states[class].budgets.iter().flatten() {
            members[cursor[budget]] = class;
            cursor[budget] += 1;
        }
    }
    if budgets.len() <= SCAN_BUDGETS {
        // Few links: a full scan per round is cheaper than heap upkeep.
        // Ties keep first-seen order, so equal shares resolve deterministically.
        while let Some((bottleneck, share)) = budgets
            .iter()
            .enumerate()
            .filter(|(_, budget)| budget.active > 0)
            .map(|(budget_index, budget)| (budget_index, budget.share()))
            .min_by(|left, right| left.1.total_cmp(&right.1))
        {
            fix_bottleneck(
                bottleneck,
                share,
                member_starts,
                members,
                states,
                budgets,
                |_, _| {},
            );
        }
        return;
    }
    // A round queues the new share of each budget it charged, and a popped
    // share that no longer matches its budget is stale. Each round thus fixes
    // the jobs of the smallest current share, first-seen budget on ties, as
    // the scan does.
    bottlenecks.clear();
    bottlenecks.extend(
        budgets
            .iter()
            .enumerate()
            .map(|(budget, state)| Bottleneck {
                share: state.share(),
                budget,
            }),
    );
    while let Some(Bottleneck {
        share,
        budget: bottleneck,
    }) = bottlenecks.pop()
    {
        let state = &budgets[bottleneck];
        if state.active == 0 || state.share().total_cmp(&share).is_ne() {
            continue;
        }
        fix_bottleneck(
            bottleneck,
            share,
            member_starts,
            members,
            states,
            budgets,
            |budget, link| {
                bottlenecks.push(Bottleneck {
                    share: link.share(),
                    budget,
                });
            },
        );
    }
}

/// Fix the unfixed classes of `bottleneck` at `share` and charge their other
/// link, reporting each charged budget that still has a job to fix.
fn fix_bottleneck(
    bottleneck: usize,
    share: f64,
    member_starts: &[usize],
    members: &[usize],
    states: &mut [ClassState],
    budgets: &mut [Budget],
    mut charged: impl FnMut(usize, &Budget),
) {
    let end = member_starts
        .get(bottleneck + 1)
        .copied()
        .unwrap_or(members.len());
    for &class in &members[member_starts[bottleneck]..end] {
        let class = &mut states[class];
        if std::mem::replace(&mut class.fixed, true) {
            continue;
        }
        class.rate = share;
        for budget in class.budgets.into_iter().flatten() {
            let link = &mut budgets[budget];
            link.active -= class.jobs;
            // A link with no job left to fix is not read again.
            if budget != bottleneck && link.active > 0 {
                // One subtraction per job: their product would round
                // differently.
                for _ in 0..class.jobs {
                    link.remaining -= share;
                }
                charged(budget, link);
            }
        }
    }
}

/// One client's next event, from [`FairTransfers::next_client_events`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClientEvent {
    /// Jobs past their first byte, by direction.
    ready: [usize; 2],
    pub(crate) at: f64,
}

/// A job waiting for its first byte, with its submission number.
struct Waiter {
    order: u64,
    job: Job,
}

impl PartialEq for Waiter {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Waiter {}

impl Ord for Waiter {
    /// The heap pops the earliest first byte first.
    fn cmp(&self, other: &Self) -> Ordering {
        other.job.ready.total_cmp(&self.job.ready)
    }
}

impl PartialOrd for Waiter {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
pub(crate) struct FairTransfers {
    now: f64,
    /// Jobs past their first byte, in submission order; completions in one
    /// step are reported in this order.
    jobs: Vec<Job>,
    /// Submission number of each job in `jobs`.
    order: Vec<u64>,
    /// Jobs waiting for their first byte. They hold no share, so they stay
    /// out of `jobs`.
    waiters: BinaryHeap<Waiter>,
    /// Jobs submitted so far; the next job's submission number.
    submitted: u64,
    /// Boxed so an idle tier stays small.
    scratch: Box<RefCell<RateScratch>>,
    rates: RefCell<Vec<f64>>,
    /// `jobs` by rate, rebuilt with `rates` and stepped with the bytes; a
    /// step reads its next completion here instead of pricing every job.
    groups: RefCell<Vec<RateGroup>>,
    /// Whether `rates` and `groups` match the current moving jobs.
    rates_valid: Cell<bool>,
    /// `next_event`, kept until the clock or the job set changes; every client
    /// of a shared pool asks between changes.
    cached_event: Cell<Option<Option<f64>>>,
    #[cfg(test)]
    pub(crate) rate_refreshes: Cell<usize>,
    /// Iterations of the `advance` loop.
    #[cfg(test)]
    steps: usize,
}

impl FairTransfers {
    pub(crate) fn now(&self) -> f64 {
        self.now
    }

    /// Moving jobs in submission order, then waiters in no particular order.
    fn all_jobs(&self) -> impl Iterator<Item = &Job> {
        self.jobs
            .iter()
            .chain(self.waiters.iter().map(|waiter| &waiter.job))
    }

    /// Whether any job names `link` in its first slot.
    pub(crate) fn has_link_jobs(&self, link: u64) -> bool {
        self.all_jobs().any(|job| job.links[0].id == link)
    }

    /// Caller must first advance to the submission time.
    pub(crate) fn submit(&mut self, job: Job) {
        debug_assert!(job.ready >= self.now);
        let order = self.submitted;
        self.submitted += 1;
        if job.ready > self.now {
            // A waiter holds no share before its first byte, so the other
            // jobs keep their rates.
            *self.cached_event.get_mut() = None;
            self.waiters.push(Waiter { order, job });
        } else {
            self.invalidate();
            self.scratch.get_mut().start_job(self.jobs.len(), &job);
            self.jobs.push(job);
            self.order.push(order);
        }
    }

    pub(crate) fn cancel(&mut self, id: u64) -> bool {
        let canceled = if let Some(index) = self.jobs.iter().position(|job| job.id == id) {
            self.jobs.remove(index);
            self.order.remove(index);
            self.scratch.get_mut().classes.of_job.remove(index);
            true
        } else {
            let before = self.waiters.len();
            self.waiters.retain(|waiter| waiter.job.id != id);
            self.waiters.len() != before
        };
        if canceled {
            self.invalidate();
        }
        canceled
    }

    /// Forget the rates and the next event after a job set change.
    fn invalidate(&mut self) {
        *self.rates_valid.get_mut() = false;
        *self.cached_event.get_mut() = None;
    }

    /// Earliest first byte still to come.
    fn first_byte(&self) -> Option<f64> {
        self.waiters.peek().map(|waiter| waiter.job.ready)
    }

    /// Move the waiters whose first byte is due into `jobs`, each at its
    /// place in submission order. Returns whether one of them has no bytes
    /// to move and so is done already.
    fn start_waiters(&mut self) -> bool {
        let mut done = false;
        while self.first_byte().is_some_and(|ready| ready <= self.now) {
            let Waiter { order, job } = self.waiters.pop().expect("a waiter is due");
            done |= job.bytes == 0.0;
            let index = self.order.partition_point(|&earlier| earlier < order);
            self.scratch.get_mut().start_job(index, &job);
            self.order.insert(index, order);
            self.jobs.insert(index, job);
            self.invalidate();
        }
        done
    }

    /// Earliest completion of `jobs` at the current `rates`: completion time
    /// grows with the bytes left at one rate, so each group's first job to
    /// finish has its fewest bytes left.
    fn next_completion(&self) -> Option<f64> {
        self.groups
            .borrow()
            .iter()
            .map(|group| finish(self.now, group.least, group.rate))
            .min_by(f64::total_cmp)
    }

    /// Recompute `rates` and their groups unless they still hold.
    fn refresh_rates(&self) {
        if self.rates_valid.get() {
            debug_assert_eq!(self.rates.borrow().len(), self.jobs.len());
            return;
        }
        #[cfg(test)]
        self.rate_refreshes.set(self.rate_refreshes.get() + 1);
        let scratch = &mut *self.scratch.borrow_mut();
        fill_rates(scratch);
        self.rates_valid.set(true);
        let RateScratch {
            classes,
            states,
            group_of_rate,
            ..
        } = scratch;
        debug_assert_eq!(classes.of_job.len(), self.jobs.len());
        let rates = &mut *self.rates.borrow_mut();
        rates.clear();
        let groups = &mut *self.groups.borrow_mut();
        groups.clear();
        group_of_rate.clear();
        rates.extend(self.jobs.iter().zip(&classes.of_job).map(|(job, &class)| {
            debug_assert!(classes.numbered[class] == Class::of(job));
            let state = &mut states[class];
            let rate = state.rate;
            // Bytes left order completions only at a positive rate; a job at
            // any other rate is a group of its own. A class's jobs share one
            // rate, so the first of them finds the group of the rest.
            let group = if rate > 0.0 {
                *state.group.get_or_insert_with(|| {
                    *group_of_rate.entry(rate.to_bits()).or_insert(groups.len())
                })
            } else {
                groups.len()
            };
            match groups.get_mut(group) {
                Some(group) => group.least = group.least.min(job.bytes),
                None => groups.push(RateGroup {
                    rate,
                    least: job.bytes,
                }),
            }
            rate
        }));
    }

    /// Earliest first-byte or completion event under the current job set.
    pub(crate) fn next_event(&self) -> Option<f64> {
        if let Some(event) = self.cached_event.get() {
            return event;
        }
        self.refresh_rates();
        let event = self
            .next_completion()
            .into_iter()
            .chain(self.first_byte())
            .min_by(f64::total_cmp);
        self.cached_event.set(Some(event));
        event
    }

    /// Whether an already computed next event is due by `target`. Computes
    /// nothing, so callers can skip a step without pricing the job set.
    pub(crate) fn known_event_due(&self, target: f64) -> bool {
        matches!(self.cached_event.get(), Some(Some(event)) if event <= target)
    }

    /// Earliest first-byte or completion event of each client with jobs, as
    /// `(client, event)` into `events`, in two passes over all jobs. `events` is
    /// cleared first and keeps its capacity. A client is a job's first link;
    /// with an unlimited second link, only a client's own jobs set their rates,
    /// so no other client's event can move its event earlier.
    pub(crate) fn next_client_events(&self, events: &mut FxHashMap<u64, ClientEvent>) {
        events.clear();
        for job in self.all_jobs() {
            debug_assert!(job.links[1].rate.is_infinite());
            let event = events.entry(job.links[0].id).or_insert(ClientEvent {
                ready: [0; 2],
                at: f64::INFINITY,
            });
            if job.ready <= self.now {
                event.ready[job.direction as usize] += 1;
            }
        }
        for job in self.all_jobs() {
            let event = events
                .get_mut(&job.links[0].id)
                .expect("the first pass counts every client");
            let at = if job.ready > self.now {
                job.ready
            } else {
                // Same arithmetic as uncoupled `fair_rates`, so the event
                // matches the boundary `advance` selects.
                let rate = job.links[0].rate / event.ready[job.direction as usize].max(1) as f64;
                self.now + job.bytes / rate
            };
            if at.total_cmp(&event.at).is_lt() {
                event.at = at;
            }
        }
    }

    /// Move service to `target`, returning `(job id, completion time)` in
    /// event order and, within one event, submission order.
    pub(crate) fn advance(&mut self, target: f64) -> Vec<(u64, f64)> {
        let target = target.max(self.now);
        let mut completed = Vec::new();
        if target > self.now {
            // Service ends at `target`, so every remaining event moves.
            *self.cached_event.get_mut() = None;
        } else if self
            .cached_event
            .get()
            .is_some_and(|event| event.is_none_or(|event| event > target))
        {
            // A known event after the current instant leaves nothing to do.
            return completed;
        }
        loop {
            #[cfg(test)]
            {
                self.steps += 1;
            }
            self.refresh_rates();
            let completion = self.next_completion();
            let event = completion
                .into_iter()
                .chain(self.first_byte())
                .min_by(f64::total_cmp);
            if self.now == target && event.is_none_or(|time| time > target) {
                // Nothing moves or becomes due at `target`, including waiters
                // a step to it made eligible; keep the event for the next poll.
                *self.cached_event.get_mut() = Some(event);
                break;
            }
            let next = event.unwrap_or(target).min(target);
            let elapsed = next - self.now;
            // The earliest completion is after `next`, so no job's is due.
            let quiet = completion.is_none_or(|time| time > next);
            let rates = self.rates.get_mut();
            let mut finished = !quiet;
            if quiet {
                for (job, &rate) in self.jobs.iter_mut().zip(rates.iter()) {
                    job.bytes = drain(job.bytes, elapsed, rate);
                }
                // Each group's fewest bytes take the same step, so they show
                // whether the step drained a job that was not due.
                for group in self.groups.get_mut() {
                    group.least = drain(group.least, elapsed, group.rate);
                    finished |= group.least == 0.0;
                }
            } else {
                for (job, &rate) in self.jobs.iter_mut().zip(rates.iter()) {
                    // The selected completion boundary is authoritative.
                    // Repeated byte subtraction at a large timestamp can leave
                    // a residual whose duration is below one clock ULP and
                    // would never drain.
                    job.bytes = if finish(self.now, job.bytes, rate) <= next {
                        0.0
                    } else {
                        drain(job.bytes, elapsed, rate)
                    };
                }
            }
            self.now = next;
            // A waiter starts after the step that reaches its first byte, so
            // it moves no bytes in that step.
            finished |= self.start_waiters();
            if finished {
                let before = completed.len();
                let now = self.now;
                let done = |job: &Job| job.bytes == 0.0;
                let mut jobs = self.jobs.iter();
                self.order
                    .retain(|_| !done(jobs.next().expect("every job has a submission number")));
                let mut jobs = self.jobs.iter();
                let classes = &mut self.scratch.get_mut().classes;
                classes
                    .of_job
                    .retain(|_| !done(jobs.next().expect("every job has a class")));
                self.jobs.retain(|job| {
                    if done(job) {
                        completed.push((job.id, now));
                    }
                    !done(job)
                });
                // A step with a due job completes it, so the groups that step
                // left alone are rebuilt before they are read.
                debug_assert!(quiet || completed.len() != before);
                if completed.len() != before {
                    self.invalidate();
                }
            }
            if event.is_none_or(|time| time > target) {
                break;
            }
        }
        completed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: f64 = 1_000_000.0;

    fn job(id: u64, client: u64, direction: Direction, ready: f64, rates: (f64, f64)) -> Job {
        Job {
            id,
            direction,
            ready,
            bytes: MB,
            links: [
                Link {
                    id: client,
                    rate: bytes_per_ms(rates.0),
                },
                Link {
                    id: 0,
                    rate: bytes_per_ms(rates.1),
                },
            ],
        }
    }

    /// One-MB job over a 1 GB/s source and destination link.
    fn pd_job(id: u64, source: u64, destination: u64) -> Job {
        let link = |id| Link {
            id,
            rate: bytes_per_ms(1.0),
        };
        Job {
            id,
            direction: Direction::Write,
            ready: 0.0,
            bytes: MB,
            links: [link(source), link(destination)],
        }
    }

    fn run(jobs: Vec<Job>) -> Vec<(u64, f64)> {
        let mut transfers = FairTransfers::default();
        jobs.into_iter().for_each(|job| transfers.submit(job));
        transfers.advance(f64::MAX)
    }

    #[test]
    fn directions_have_independent_client_and_shared_budgets() {
        // G3 tier tests cover client and shared caps within one direction.
        let rates = (1.0, 1.0);
        assert_eq!(
            run(vec![
                job(0, 0, Direction::Write, 0.0, rates),
                job(1, 0, Direction::Read, 0.0, rates),
            ]),
            [(0, 1.0), (1, 1.0)]
        );
    }

    #[test]
    fn same_time_completions_follow_event_steps() {
        // Equal timestamps follow event steps: the moving job finishes in the
        // step that makes the instantaneous waiter ready. Tiers own any other
        // same-time order.
        assert_eq!(
            run(vec![
                job(0, 0, Direction::Write, 1.0, (0.0, 0.0)),
                job(1, 1, Direction::Write, 0.0, (1.0, 0.0)),
            ]),
            [(1, 1.0), (0, 1.0)]
        );
    }

    #[test]
    fn waiters_start_at_their_place_in_submission_order() {
        // Job 1 moves from the start; job 2's first byte comes before job
        // 0's. All three land in one step, reported in submission order.
        let rates = (1.0, 0.0);
        let mut moving = job(1, 1, Direction::Write, 0.0, rates);
        moving.bytes = 2.0 * MB;
        let mut early = job(2, 2, Direction::Write, 0.5, rates);
        early.bytes = 1.5 * MB;
        assert_eq!(
            run(vec![job(0, 0, Direction::Write, 1.0, rates), moving, early]),
            [(0, 2.0), (1, 2.0), (2, 2.0)]
        );
    }

    #[test]
    fn a_waiter_counts_as_a_link_job_and_can_be_canceled() {
        let mut transfers = FairTransfers::default();
        transfers.submit(job(0, 0, Direction::Read, 1.0, (1.0, 0.0)));
        assert!(transfers.has_link_jobs(0));
        assert_eq!(transfers.next_event(), Some(1.0));
        assert!(transfers.cancel(0) && !transfers.cancel(0));
        assert!(!transfers.has_link_jobs(0) && transfers.next_event().is_none());
    }

    #[test]
    fn cancellation_reflows_the_remaining_bytes() {
        let mut transfers = FairTransfers::default();
        for id in 0..2 {
            transfers.submit(job(id, 0, Direction::Read, 0.0, (1.0, 0.0)));
        }
        assert_eq!(transfers.next_event(), Some(2.0));
        assert!(transfers.advance(1.0).is_empty());
        assert_eq!(transfers.next_event(), Some(2.0));
        assert!(transfers.cancel(0) && !transfers.cancel(0));
        assert!(!transfers.has_link_jobs(1) && transfers.has_link_jobs(0));
        assert_eq!(transfers.next_event(), Some(1.5));
        assert_eq!(transfers.advance(10.0), [(1, 1.5)]);
        assert!(transfers.next_event().is_none() && transfers.now() == 10.0);
    }

    #[test]
    fn single_link_shares_are_equal() {
        let jobs = (0..4)
            .map(|id| job(id, id % 2, Direction::Read, 0.0, (1.0, 0.0)))
            .collect::<Vec<_>>();
        assert_eq!(fair_rates(&jobs, 0.0), [MB / 2.0; 4]);
    }

    #[test]
    fn waiters_hold_no_share() {
        let jobs = vec![
            job(0, 0, Direction::Read, 0.0, (1.0, 0.0)),
            job(1, 0, Direction::Read, 1.0, (1.0, 0.0)),
        ];
        assert_eq!(fair_rates(&jobs, 0.0), [MB, 0.0]);
        assert_eq!(fair_rates(&jobs, 1.0), [MB / 2.0; 2]);
    }

    #[test]
    fn a_completion_reflows_its_link() {
        // Two reads share 1 GB/s until the 1 MB one lands at 2; the other's
        // last MB then moves alone.
        let mut long = job(1, 0, Direction::Read, 0.0, (1.0, 0.0));
        long.bytes = 2.0 * MB;
        assert_eq!(
            run(vec![job(0, 0, Direction::Read, 0.0, (1.0, 0.0)), long]),
            [(0, 2.0), (1, 3.0)]
        );
    }

    #[test]
    fn rates_are_reused_until_a_first_byte() {
        let mut transfers = FairTransfers::default();
        let mut moving = job(0, 0, Direction::Read, 0.0, (1.0, 0.0));
        moving.bytes = 2.0 * MB;
        transfers.submit(moving);
        assert_eq!(transfers.next_event(), Some(2.0));
        // A waiter holds no share, so submitting it keeps the moving rate.
        transfers.submit(job(1, 0, Direction::Read, 1.0, (1.0, 0.0)));
        assert_eq!(transfers.next_event(), Some(1.0));
        assert!(transfers.advance(0.5).is_empty());
        assert_eq!(transfers.next_event(), Some(1.0));
        assert_eq!(transfers.rate_refreshes.get(), 1);
        // The waiter's first byte halves the moving job's share.
        assert!(transfers.advance(1.0).is_empty());
        assert_eq!(transfers.next_event(), Some(3.0));
        assert_eq!(transfers.rate_refreshes.get(), 2);
        assert_eq!(transfers.advance(f64::MAX), [(0, 3.0), (1, 3.0)]);
    }

    #[test]
    fn next_event_follows_same_instant_changes() {
        let mut transfers = FairTransfers::default();
        transfers.submit(job(0, 0, Direction::Read, 0.0, (1.0, 0.0)));
        // Nothing is due now: the first advance scans once and keeps the
        // event, so polls and later advances at this instant do no work.
        assert!(transfers.advance(0.0).is_empty());
        assert_eq!(transfers.cached_event.get(), Some(Some(1.0)));
        assert!(transfers.advance(0.0).is_empty());
        assert_eq!((transfers.steps, transfers.rate_refreshes.get()), (1, 1));
        // A peer on the same link halves the share; its removal restores it.
        transfers.submit(job(1, 0, Direction::Read, 0.0, (1.0, 0.0)));
        assert_eq!(transfers.next_event(), Some(2.0));
        assert!(transfers.cancel(1));
        assert_eq!(transfers.next_event(), Some(1.0));
        assert_eq!(transfers.advance(1.0), [(0, 1.0)]);
    }

    #[test]
    fn pool_capacity_a_capped_client_leaves_goes_to_other_clients() {
        // Client 1's nine jobs saturate its 3 GB/s link, so the 10 GB/s pool
        // still has 7 GB/s for client 0, which then hits its own 3 GB/s cap.
        let mut jobs = vec![job(0, 0, Direction::Read, 0.0, (3.0, 10.0))];
        jobs.extend((1..10).map(|id| job(id, 1, Direction::Read, 0.0, (3.0, 10.0))));
        let rates = fair_rates(&jobs, 0.0);
        assert_eq!(rates[0], 3.0 * MB);
        assert!(rates[1..].iter().all(|&rate| rate == 3.0 * MB / 9.0));
    }

    #[test]
    fn a_saturated_pool_is_shared_per_transfer() {
        // The pool binds before either client link, so all ten transfers get
        // 2 GB/s: client 1 moves 18 GB/s and client 0 moves 2 GB/s, as under
        // the previous min(client / n_client, pool / n_total) rule.
        let mut jobs = vec![job(0, 0, Direction::Read, 0.0, (32.0, 20.0))];
        jobs.extend((1..10).map(|id| job(id, 1, Direction::Read, 0.0, (32.0, 20.0))));
        assert_eq!(fair_rates(&jobs, 0.0), [2.0 * MB; 10]);
    }

    #[test]
    fn a_saturated_pool_is_shared_equally() {
        let jobs = (0..4)
            .map(|id| job(id, id, Direction::Read, 0.0, (32.0, 80.0)))
            .collect::<Vec<_>>();
        assert_eq!(fair_rates(&jobs, 0.0), [20.0 * MB; 4]);
    }

    #[test]
    fn source_and_destination_links_are_both_respected() {
        // Destination 10 receives from sources 1, 2 and 3, so each gets a
        // third. Source 1 also sends to destination 11 and gives that job the
        // two thirds its first job cannot use.
        let jobs = vec![
            pd_job(0, 1, 10),
            pd_job(1, 2, 10),
            pd_job(2, 3, 10),
            pd_job(3, 1, 11),
        ];
        let rates = fair_rates(&jobs, 0.0);
        assert!(rates[..3].iter().all(|&rate| rate == MB / 3.0));
        assert!((rates[3] - 2.0 * MB / 3.0).abs() < 1e-6);
    }

    #[test]
    fn transfers_into_one_destination_serialize_its_link() {
        // Two 1 MB transfers from different sources into one destination at
        // 1 GB/s take 2 ms together, not 1 ms each.
        assert_eq!(
            run(vec![pd_job(0, 1, 10), pd_job(1, 2, 10)]),
            [(0, 2.0), (1, 2.0)]
        );
        assert_eq!(
            run(vec![pd_job(0, 1, 10), pd_job(1, 2, 11)]),
            [(0, 1.0), (1, 1.0)]
        );
    }

    #[test]
    fn a_client_event_ignores_other_clients_under_an_unlimited_shared_rate() {
        let mut transfers = FairTransfers::default();
        let mut events = FxHashMap::default();
        let mut event = |transfers: &FairTransfers, client| {
            transfers.next_client_events(&mut events);
            events.get(&client).map(|event| event.at)
        };
        // Client 0: two 1 MB reads share 1 GB/s; client 1: one read ready at 0.5.
        for id in 0..2 {
            transfers.submit(job(id, 0, Direction::Read, 0.0, (1.0, 0.0)));
        }
        transfers.submit(job(2, 1, Direction::Read, 0.5, (1.0, 0.0)));
        assert_eq!(transfers.next_event(), Some(0.5));
        assert_eq!(event(&transfers, 0), Some(2.0));
        assert_eq!(event(&transfers, 1), Some(0.5));
        assert_eq!(event(&transfers, 7), None);
        // Each prediction is the boundary `advance` selects.
        assert_eq!(transfers.advance(1.0), []);
        assert_eq!(event(&transfers, 1), Some(1.5));
        assert_eq!(transfers.advance(2.0), [(2, 1.5), (0, 2.0), (1, 2.0)]);
        assert_eq!(event(&transfers, 0), None);
    }

    /// Progressive filling with a full scan per round, the definition the
    /// heap must reproduce exactly.
    fn reference_rates(jobs: &[Job]) -> Vec<f64> {
        let mut keys = Vec::<(usize, u64, Direction)>::new();
        let mut remaining = Vec::<f64>::new();
        let mut active = Vec::<usize>::new();
        let own = jobs
            .iter()
            .map(|job| {
                std::array::from_fn::<_, 2, _>(|slot| {
                    let link = job.links[slot];
                    let key = (slot, link.id, job.direction);
                    let budget = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                        keys.push(key);
                        remaining.push(link.rate);
                        active.push(0);
                        keys.len() - 1
                    });
                    active[budget] += 1;
                    budget
                })
            })
            .collect::<Vec<_>>();
        let mut rates = vec![f64::NAN; jobs.len()];
        while let Some((bottleneck, share)) = (0..keys.len())
            .filter(|&budget| active[budget] > 0)
            .map(|budget| (budget, remaining[budget].max(0.0) / active[budget] as f64))
            .min_by(|left, right| left.1.total_cmp(&right.1))
        {
            for job in 0..jobs.len() {
                if !rates[job].is_nan() || !own[job].contains(&bottleneck) {
                    continue;
                }
                rates[job] = share;
                for budget in own[job] {
                    active[budget] -= 1;
                    if budget != bottleneck {
                        remaining[budget] -= share;
                    }
                }
            }
        }
        rates
    }

    /// The rates of `transfers` are those of `reference_rates` bit for bit,
    /// and its groups give the earliest completion of its jobs.
    fn assert_reference_rates(transfers: &FairTransfers) {
        transfers.refresh_rates();
        let rates = transfers.rates.borrow();
        let bits = |rates: &[f64]| rates.iter().map(|rate| rate.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&rates), bits(&reference_rates(&transfers.jobs)));
        let completion = transfers
            .jobs
            .iter()
            .zip(rates.iter())
            .map(|(job, &rate)| finish(transfers.now, job.bytes, rate))
            .min_by(f64::total_cmp);
        assert_eq!(transfers.next_completion(), completion);
    }

    #[test]
    fn heap_filling_matches_full_scan_filling() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let mut heap_cases = 0;
        for case in 0..600 {
            // Alternate small instances (scan) with large ones (heap).
            let span = if case % 2 == 0 { 6 } else { 48 };
            let sources = 1 + next(span);
            let destinations = 1 + next(span);
            let jobs = (0..1 + next(4 * span))
                .map(|id| {
                    let link = |id: u64, gbps: u64| Link {
                        id,
                        rate: bytes_per_ms(1.0 + gbps as f64),
                    };
                    let source = next(sources);
                    let destination = next(destinations);
                    Job {
                        id,
                        direction: Direction::Write,
                        ready: 0.0,
                        bytes: MB,
                        links: [link(source, source % 3), link(destination, destination % 4)],
                    }
                })
                .collect::<Vec<_>>();
            let mut transfers = FairTransfers::default();
            jobs.into_iter().for_each(|job| transfers.submit(job));
            assert_reference_rates(&transfers);
            heap_cases += usize::from(transfers.scratch.borrow().budgets.len() > SCAN_BUDGETS);
        }
        assert!(heap_cases > 50, "only {heap_cases} instances used the heap");
    }

    #[test]
    fn classes_follow_the_moving_jobs_through_every_change() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        let mut transfers = FairTransfers::default();
        let (mut shared, mut idle, mut resets, mut canceled) = (0, 0, 0, 0);
        for id in 0..2_000 {
            // Four sources and three destinations, so most jobs share their
            // class with another. One job in three waits for its first byte
            // and then starts between earlier and later submissions.
            let link = |id: u64| Link {
                id,
                rate: bytes_per_ms(1.0 + id as f64),
            };
            let was_empty = transfers.jobs.is_empty();
            transfers.submit(Job {
                id,
                direction: Direction::Write,
                ready: transfers.now() + [0.0, 0.0, 0.5][next(3) as usize],
                bytes: MB * (1 + next(4)) as f64,
                links: [link(next(4)), link(next(3))],
            });
            if was_empty && !transfers.jobs.is_empty() {
                let classes = &transfers.scratch.borrow().classes;
                assert_eq!(classes.numbered.len(), 1);
                assert_eq!(classes.numbers.len(), 1);
                resets += 1;
            }
            match next(40) {
                // Run dry: the next job starts the class numbers again.
                0 => drop(transfers.advance(transfers.now() + 100.0)),
                1..=4 if !transfers.jobs.is_empty() => {
                    let victim = transfers.jobs[next(transfers.jobs.len() as u64) as usize].id;
                    assert!(transfers.cancel(victim));
                    canceled += 1;
                }
                5..=19 => drop(transfers.advance(transfers.now() + 0.25 * next(4) as f64)),
                _ => {}
            }
            assert_reference_rates(&transfers);
            let classes = &transfers.scratch.borrow().classes;
            shared += usize::from(classes.numbered.len() < transfers.jobs.len());
            idle += usize::from(transfers.jobs.is_empty());
        }
        assert!(shared > 1_000, "only {shared} job sets shared a class");
        assert!(idle > 10, "only {idle} job sets were empty");
        assert!(resets > 10, "only {resets} idle class resets");
        assert!(canceled > 50, "only {canceled} moving jobs were canceled");
    }

    #[test]
    fn classes_reset_before_refresh_and_ignore_unlimited_link_ids() {
        // Cancel every moving job without an intermediate empty refresh so
        // `present` still holds indices beyond `classes.numbered` on the next
        // fill.
        let mut transfers = FairTransfers::default();
        transfers.submit(pd_job(0, 0, 10));
        transfers.submit(pd_job(1, 1, 11));
        assert_reference_rates(&transfers);
        assert!(transfers.cancel(0) && transfers.cancel(1));
        transfers.submit(pd_job(2, 2, 12));
        assert_reference_rates(&transfers);
        assert_eq!(transfers.scratch.borrow().classes.numbered.len(), 1);

        // Distinct IDs on an unlimited link collapse into one class in either
        // slot.
        for unlimited_slot in [0, 1] {
            let mut transfers = FairTransfers::default();
            for id in 0..3 {
                let mut links = [
                    Link { id: 0, rate: MB },
                    Link {
                        id,
                        rate: f64::INFINITY,
                    },
                ];
                if unlimited_slot == 0 {
                    links.swap(0, 1);
                }
                transfers.submit(Job {
                    id,
                    direction: Direction::Write,
                    ready: 0.0,
                    bytes: MB,
                    links,
                });
            }
            transfers.refresh_rates();
            assert_eq!(transfers.scratch.borrow().classes.numbered.len(), 1);
            assert_eq!(*transfers.rates.borrow(), [MB / 3.0; 3]);
        }
    }

    #[test]
    fn classes_stay_bounded_under_overlapping_client_churn() {
        let limit = COMPACT_MIN_CLASSES * 2 + 1;

        // Overlapping client joins and retirements while a background transfer
        // keeps `jobs` non-empty, including non-ascending class numbers across
        // compaction (class 1 ahead of re-submitted class 0).
        let mut transfers = FairTransfers::default();
        let mut background = job(0, 0, Direction::Write, 0.0, (2.0, 4.0));
        background.bytes = 10_000.0 * MB;
        transfers.submit(background);
        let mut background_two = job(1, 1, Direction::Write, 0.0, (2.0, 4.0));
        background_two.bytes = 10_000.0 * MB;
        transfers.submit(background_two);
        assert!(transfers.cancel(0));
        let mut background_rejoined = job(2, 0, Direction::Write, 0.0, (2.0, 4.0));
        background_rejoined.bytes = 10_000.0 * MB;
        transfers.submit(background_rejoined);
        let mut next_id = 3_u64;
        for client in 2..=1_000_u64 {
            let now = transfers.now();
            let write_id = next_id;
            let read_id = next_id + 1;
            next_id += 2;
            transfers.submit(job(write_id, client, Direction::Write, now, (2.0, 4.0)));
            transfers.submit(job(read_id, client, Direction::Read, now, (2.0, 4.0)));
            assert_reference_rates(&transfers);
            let done = transfers.advance(now + 2.0);
            assert!(done.iter().any(|&(id, _)| id == write_id));
            assert!(done.iter().any(|&(id, _)| id == read_id));
            assert_eq!(
                transfers.jobs.len(),
                2,
                "both background jobs must stay active"
            );
            let scratch = transfers.scratch.borrow();
            assert!(scratch.classes.numbered.len() <= limit);
            assert!(scratch.classes.numbers.len() <= limit);
            assert!(scratch.states.len() <= limit);
        }
        assert_eq!(transfers.advance(f64::MAX).len(), 2);

        // Repeated submit+cancel churn without an intermediate refresh still
        // bounds `Classes` and leaves `present`/`states` consistent.
        let mut transfers = FairTransfers::default();
        transfers.submit(job(0, 0, Direction::Write, 0.0, (2.0, 4.0)));
        assert_reference_rates(&transfers);
        for client in 1..=500_u64 {
            transfers.submit(job(client, client, Direction::Write, 0.0, (2.0, 4.0)));
            assert!(transfers.cancel(client));
            let classes = &transfers.scratch.borrow().classes;
            assert!(classes.numbered.len() <= limit);
            assert!(classes.numbers.len() <= limit);
        }
        assert_reference_rates(&transfers);

        // Many jobs in one class alongside churning clients trigger compaction
        // from `fill_rates` based on live class count rather than job count.
        let mut transfers = FairTransfers::default();
        for id in 0..200_u64 {
            let mut long = job(id, 0, Direction::Write, 0.0, (2.0, 4.0));
            long.bytes = 10_000.0 * MB;
            transfers.submit(long);
        }
        for client in 1..=300_u64 {
            let now = transfers.now();
            let id = 200 + client;
            let mut short = job(id, client, Direction::Read, now, (2.0, 4.0));
            short.bytes = MB;
            transfers.submit(short);
            assert_reference_rates(&transfers);
            let done = transfers.advance(now + 1.0);
            assert_eq!(done.len(), 1);
            assert_eq!(done[0].0, id);
            let scratch = transfers.scratch.borrow();
            assert!(scratch.classes.numbered.len() <= limit);
            assert!(scratch.classes.numbers.len() <= limit);
            assert!(scratch.states.len() <= limit);
        }
        assert_eq!(transfers.jobs.len(), 200);
        assert_reference_rates(&transfers);
    }

    #[test]
    fn an_empty_waiter_completes_in_the_step_that_starts_it() {
        // Both first bytes come at 1 ms. Job 1 has nothing to move and is done
        // in the step that reaches them; job 0 moves its bytes in the next.
        let mut empty = job(1, 1, Direction::Write, 1.0, (0.0, 0.0));
        empty.bytes = 0.0;
        assert_eq!(
            run(vec![job(0, 0, Direction::Write, 1.0, (0.0, 0.0)), empty]),
            [(1, 1.0), (0, 1.0)]
        );
    }

    #[test]
    fn a_step_short_of_a_completion_can_drain_the_job() {
        // 35 kB at 1 GB/s end at 0.035 ms. One ULP earlier the job is not
        // due, but the bytes the step moves round to all of them.
        let mut short = job(0, 0, Direction::Write, 0.0, (1.0, 0.0));
        short.bytes = 35_000.0;
        let mut transfers = FairTransfers::default();
        transfers.submit(short);
        let target = 0.035_f64.next_down();
        assert!(transfers.next_event().is_some_and(|event| event > target));
        assert_eq!(transfers.advance(target), [(0, target)]);
    }
}
