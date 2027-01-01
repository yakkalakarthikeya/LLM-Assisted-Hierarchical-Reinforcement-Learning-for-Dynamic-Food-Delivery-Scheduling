"""Episode metrics, with explicit denominators and units."""
import numpy as np

def episode_metrics(env, scheduling_latency=()):
    completed = [o for o in env.orders if o.status == "completed"]
    unserved = [o for o in env.orders if o.status == "unserved"]
    durations = [o.completed_at-o.arrival for o in completed]
    waits = [o.picked_at-o.arrival for o in completed]
    lateness = [max(0, o.completed_at-o.deadline) for o in completed]
    counts = np.array([r.workload for r in env.riders], dtype=float)
    def mean(xs):
        return float(np.mean(xs)) if len(xs) else 0.0
    def quantile(xs, q):
        return float(np.quantile(xs, q)) if len(xs) else 0.0
    stats = env.interpreter.stats
    total = len(env.orders)
    tight = [o for o in env.orders if o.deadline - o.arrival <= 30]
    long = [o for o in env.orders if env.router.path(o.restaurant.location, o.customer).distance >= 3]
    def unserved_rate(orders):
        return 100*sum(o.status == "unserved" for o in orders)/max(1, len(orders))
    distance = sum(r.total_distance for r in env.riders)
    return dict(
        average_delivery_minutes=mean(durations), average_customer_wait_minutes=mean(waits),
        p90_delivery_minutes=quantile(durations, .90), p95_delivery_minutes=quantile(durations, .95),
        late_percent=100*sum(x > 0 for x in lateness)/max(1, len(completed)),
        on_time_percent=100*sum(x == 0 for x in lateness)/max(1, len(completed)),
        on_time_all_percent=100*sum(x == 0 for x in lateness)/total,
        unserved_percent=100*len(unserved)/total,
        offered_orders=total,
        reserved_assignments=sum(d["reserved"] for d in env.decisions),
        tight_orders=len(tight), tight_unserved_percent=unserved_rate(tight),
        long_orders=len(long), long_unserved_percent=unserved_rate(long),
        average_lateness_minutes=mean(lateness), completed=len(completed),
        throughput_per_hour=len(completed)*60/max(1e-9, env.now),
        unserved=len(unserved), overdue=sum(
            o.deadline < (o.completed_at if o.completed_at is not None else
                          o.unserved_at if o.unserved_at is not None else env.now)
            for o in env.orders),
        rider_distance_km=distance, km_per_offered_order=distance/total,
        rider_travel_minutes=sum(r.travel_time for r in env.riders),
        workload_imbalance=float(counts.std()/max(1, counts.mean())) if len(counts) else 0.0,
        invalid_assignments=env.invalid_assignments, service_failures=len(unserved), reassignments=0,
        scheduling_latency_ms=1000*mean(scheduling_latency),
        p95_scheduling_latency_ms=1000*quantile(scheduling_latency, .95),
        llm_latency_ms=1000*stats["latency_seconds"], llm_cost_estimate=stats["estimated_cost"],
        llm_cost_configured=int(bool(env.config.llm.input_cost_per_million or env.config.llm.output_cost_per_million)),
        llm_api_calls=stats["calls"], llm_cache_hits=stats["cache_hits"],
        llm_input_tokens=stats["input_tokens"], llm_output_tokens=stats["output_tokens"],
        llm_failures=stats["failures"], reward=env.reward.total)
