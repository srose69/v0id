package v0id

import (
	"runtime"
	"sync"
	"sync/atomic"
)

type paddedCounter struct {
	v atomic.Int64
	_ [56]byte
}

// Pool is an SPMD thread pool: every goroutine runs the same function, big stages are split with Par.pfor and
// ended by a spin barrier, small computations are repeated per goroutine (cheaper than a barrier).
type Pool struct {
	n        int
	fn       func(tid int)
	gen      atomic.Uint32
	done     atomic.Int32
	arrived  atomic.Int32
	bgen     atomic.Uint32
	quit     atomic.Bool
	sleepers atomic.Int32
	mu       sync.Mutex
	cond     *sync.Cond
	counters [4]paddedCounter
	wg       sync.WaitGroup
}

const spinLimit = 200000

// NewPool starts n-1 workers (the caller of Run is thread 0). n is clamped to GOMAXPROCS: spinning barriers
// need every participant to be running.
func NewPool(n int) *Pool {
	if n < 1 {
		n = 1
	}
	if p := runtime.GOMAXPROCS(0); n > p {
		n = p
	}
	pl := &Pool{n: n}
	pl.cond = sync.NewCond(&pl.mu)
	for tid := 1; tid < n; tid++ {
		pl.wg.Add(1)
		go pl.worker(tid)
	}
	return pl
}

// Threads is the number of participants.
func (p *Pool) Threads() int { return p.n }

func (p *Pool) worker(tid int) {
	defer p.wg.Done()
	var seen uint32
	for {
		spins := 0
		for p.gen.Load() == seen {
			spins++
			if spins&63 == 0 {
				runtime.Gosched()
			}
			if spins > spinLimit {
				p.sleepers.Add(1)
				p.mu.Lock()
				for p.gen.Load() == seen {
					p.cond.Wait()
				}
				p.mu.Unlock()
				p.sleepers.Add(-1)
			}
		}
		seen = p.gen.Load()
		if p.quit.Load() {
			return
		}
		p.fn(tid)
		p.done.Add(1)
	}
}

// Run calls f(tid) on every thread (the caller is thread 0) and waits for all of them.
func (p *Pool) Run(f func(tid int)) {
	p.fn = f
	p.done.Store(0)
	for i := range p.counters {
		p.counters[i].v.Store(0)
	}
	p.gen.Add(1)
	if p.sleepers.Load() > 0 {
		p.mu.Lock()
		p.cond.Broadcast()
		p.mu.Unlock()
	}
	f(0)
	spins := 0
	for int(p.done.Load()) != p.n-1 {
		spins++
		if spins&63 == 0 {
			runtime.Gosched()
		}
	}
}

// Stop ends the workers.
func (p *Pool) Stop() {
	p.quit.Store(true)
	p.gen.Add(1)
	p.mu.Lock()
	p.cond.Broadcast()
	p.mu.Unlock()
	p.wg.Wait()
}

func (p *Pool) barrier() {
	if p.n == 1 {
		return
	}
	g := p.bgen.Load()
	if int(p.arrived.Add(1)) == p.n {
		p.arrived.Store(0)
		p.bgen.Add(1)
		return
	}
	spins := 0
	for p.bgen.Load() == g {
		spins++
		if spins&63 == 0 {
			runtime.Gosched()
		}
	}
}

// Par is the per-thread handle. Every thread must make the same sequence of pfor calls.
type Par struct {
	pool *Pool
	tid  int
	call int
	buf  []float32 // one decoded weight row
	ow   []float32 // per-window attention outputs
	qv   []float32
}

// NewPar makes the handle of thread tid; maxK is the longest weight row (the input width of any matrix).
func NewPar(p *Pool, tid, maxK int) *Par {
	return &Par{pool: p, tid: tid, buf: make([]float32, maxK+16), ow: make([]float32, 16*256), qv: make([]float32, 256)}
}

func (p *Par) pfor(n, grain int, f func(i int)) {
	if n == 0 {
		return
	}
	pool := p.pool
	if pool.n == 1 {
		for i := 0; i < n; i++ {
			f(i)
		}
		return
	}
	ctr := &pool.counters[p.call&3].v
	if p.tid == 0 {
		pool.counters[(p.call+2)&3].v.Store(0)
	}
	p.call++
	for {
		first := int(ctr.Add(int64(grain))) - grain
		if first >= n {
			break
		}
		last := minInt(first+grain, n)
		for i := first; i < last; i++ {
			f(i)
		}
	}
	pool.barrier()
}
