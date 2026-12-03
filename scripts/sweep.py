import sys, json
sys.path.insert(0, '.')
from gpunet.trace import load_nodes, load_jobs
from gpunet.sim import Sim, Config
nodes = load_nodes(150)
pols = sys.argv[2].split(',') if len(sys.argv) > 2 else ['baseline','central','protocol']
for L in [float(x) for x in sys.argv[1].split(',')]:
    jobs, comp = load_jobs(nodes, target_load=L)
    for p in pols:
        m = Sim(nodes, jobs, Config(policy=p)).run().metrics()
        print(L, p, 'util %.3f' % m['gpu_utilization'], 'alloc mean %.1f p50 %.2f p95 %.1f' % (m['allocation_latency_s']['mean'], m['allocation_latency_s']['p50'], m['allocation_latency_s']['p95']),
              'neg ms %.0f' % m['negotiation_latency_ms']['mean'], 'jct %.2f' % m['jct_mean_h'], 'thr %.0f' % m['throughput_jobs_per_h'], flush=True)
