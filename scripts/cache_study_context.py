"""Generate a bounded archive of real model outputs for the synthetic study corpus."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from food_delivery_rl.config import LLMConfig
from food_delivery_rl.llm.interpreter import ContextInterpreter
from food_delivery_rl.simulator.generator import NOTES
from food_delivery_rl.training.study import DEFAULT_OUTPUT, configuration, protocol


def texts(output):
    corpus = set()
    for scenario in protocol()["scenarios"]:
        sim = configuration(scenario, "keyword", output).simulation
        styles = (NOTES[2],) if scenario == "unseen" else NOTES[:2]
        for prep, traffic, staffing in product((sim.prep_delay > 0,),
                (False, True) if sim.traffic_peak > 1.8 else (False,),
                (False, True) if sim.rider_shortage else (False,)):
            for notes in styles:
                corpus.add(tuple(note for note, flag in zip(notes,(prep,traffic,staffing)) if flag)
                           or (notes[3],))
    return sorted(corpus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-source", help="Record the exact model revision or artifact source")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8409/v1/chat/completions")
    parser.add_argument("--key-env", default="")
    parser.add_argument("--schema", action="store_true", help="Use JSON schema constrained generation")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    host = urlsplit(args.endpoint).hostname
    if not args.key_env and host not in ("localhost","127.0.0.1","::1"):
        parser.error("Specify --key-env for remote API calls")
    llm = ContextInterpreter(LLMConfig(mode="api", endpoint=args.endpoint, model=args.model,
                                     api_key_env=args.key_env, reuse_messages=True, timeout=60,
                                     structured_schema=args.schema,
                                     cache_path=str(output/"llm_cache.json")))
    corpus = texts(output)
    for index, messages in enumerate(corpus, 1):
        ctx = llm.interpret(f"template-{index}", messages)
        if ctx.source not in ("api","cached"):
            raise RuntimeError(f"Template {index} failed: {llm.last_error}. No study source was saved.")
        print(f"Template {index}/{len(corpus)}: {ctx.source}", flush=True)
    info = dict(model=args.model, model_source=args.model_source, endpoint=args.endpoint, templates=len(corpus),
                structured_schema=args.schema,
                stats=llm.stats, records=llm.records)
    record = output/"context_source.json"
    temporary = record.with_suffix(".tmp")
    temporary.write_text(json.dumps(info, indent=2), encoding="utf-8")
    temporary.replace(record)


if __name__ == "__main__":
    main()
