module graph

import base.errors
import collections.bitset
import collections.queue

// FrontierPushOutcome distinguishes enqueue success, deduplication, and capacity exhaustion
// so callers never conflate an already-queued vertex with a dropped vertex on full capacity.
// Zero value `.unset` is invalid.
pub enum FrontierPushOutcome {
	unset
	enqueued
	already_present
	full
}

// Frontier is a strictly bounded FIFO traversal working set backed by
// `collections.queue.Ring[int]` and `collections.bitset.BitSet` for O(1)
// membership tracking without unbounded heap growth.
// Single owner; call `destroy()` idempotently under `-gc none`.
pub struct Frontier {
mut:
	max_nodes   int
	ring        queue.Ring[int]
	queued      bitset.BitSet
	initialized bool
}

// new_frontier constructs a bounded Frontier for graphs up to `max_nodes` vertices
// with fixed FIFO queue capacity `capacity`.
pub fn new_frontier(max_nodes int, capacity int) !Frontier {
	_ = max_nodes
	_ = capacity
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// is_valid reports whether f holds a live initialized Frontier.
pub fn (f &Frontier) is_valid() bool {
	return f.initialized && f.max_nodes > 0 && f.ring.is_initialized() && f.queued.is_valid()
}

// len returns the current number of queued vertex indices (0 if uninitialized).
pub fn (f &Frontier) len() int {
	return if f.is_valid() { f.ring.len() } else { 0 }
}

// cap returns the fixed queue capacity of f (0 if uninitialized).
pub fn (f &Frontier) cap() int {
	return if f.is_valid() { f.ring.cap() } else { 0 }
}

// max_nodes returns the vertex universe bound of f (0 if uninitialized).
pub fn (f &Frontier) max_nodes() int {
	return if f.is_valid() { f.max_nodes } else { 0 }
}

// is_empty reports whether f currently holds zero queued indices.
pub fn (f &Frontier) is_empty() bool {
	return f.len() == 0
}

// contains reports whether `node_idx` is currently queued in f (false if out of range or uninitialized).
pub fn (f &Frontier) contains(node_idx int) bool {
	if !f.is_valid() || node_idx < 0 || node_idx >= f.max_nodes {
		return false
	}
	res := f.queued.test(node_idx) or {
		errors.destroy_error(err)
		return false
	}
	return res
}

// push enqueues `node_idx` (no-op if already queued), failing atomically with
// `err_limit_exceeded` when full or `err_invalid_node` when out of `[0, max_nodes)`.
pub fn (mut f Frontier) push(node_idx int) ! {
	_ = node_idx
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized frontier')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// try_push attempts to enqueue `node_idx` without failing on full capacity, returning
// `.enqueued`, `.already_present`, or `.full` (never conflating duplicates with overflow).
pub fn (mut f Frontier) try_push(node_idx int) !FrontierPushOutcome {
	_ = node_idx
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized frontier')
	}
	return errors.new_literal(err_stub_not_impl, .unsupported, 'not implemented')
}

// pop removes and returns the oldest queued vertex index, or none when empty.
pub fn (mut f Frontier) pop() ?int {
	if !f.is_valid() {
		return none
	}
	return none
}

// clear empties the queue and resets all membership bits while retaining capacity.
pub fn (mut f Frontier) clear() {
	if f.is_valid() {
		f.ring.clear()
		f.queued.clear()
	}
}

// destroy releases the underlying ring and bitset idempotently.
pub fn (mut f Frontier) destroy() {
	f.ring.destroy()
	f.queued.destroy()
	f = Frontier{}
}
