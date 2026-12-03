"""The command line of the harness, for a script that runs episodes of a policy:

    parser = argparse.ArgumentParser(); ...; trip.cli.add_arguments(parser)
    args = parser.parse_args()
    policy = trip.cli.wrap_policy(policy, args)        # the policy itself without --method

The script writes ``policy.report()`` into each episode's row under ROW_KEY when ``args.method`` is set, and
``args.output`` is the folder of those rows.
"""
import json
from pathlib import Path

from trip import llm

ROW_KEY = 'agent'               # where an episode's row keeps Agent.report()


def add_arguments(parser):
    from trip.methods import METHODS
    parser.add_argument('--method', choices=sorted(METHODS),
                        help='put the policy behind an agent (trip/methods.py); without it the policy runs alone')
    parser.add_argument('--agent-model', help="the agent's model, an OpenAI model priced in trip/llm.py (default gpt-6.1-sol)")
    parser.add_argument('--agent-effort', help="the agent's reasoning effort (default xhigh; empty: none sent)")
    parser.add_argument('--budget-usd', type=float,
                        help='stop calling the API once the run has spent this much ($); every paid call is written to the ledger')
    parser.add_argument('--episode-usd', type=float,
                        help='end an episode once its agent has spent this much ($): a run limit, the episode kept')
    parser.add_argument('--ledger', help='the ledger file (default <output>/ledger.jsonl); runs that share one share the budget')
    parser.add_argument('--dry-run', action='store_true',
                        help='call no API: a stand-in agent calls every tool and finishes, to check the plumbing')


def wrap_policy(policy, args):
    """``policy`` behind the agent ``args`` ask for (add_arguments), or as it is."""
    from trip.methods import METHODS
    name = getattr(args, 'method', None)
    if not name:
        return policy
    config = METHODS[name]()
    if getattr(args, 'agent_model', None):
        config.model = args.agent_model
    if getattr(args, 'agent_effort', None) is not None:
        config.effort = args.agent_effort or None
    if getattr(args, 'episode_usd', None) is not None:
        config.episode_usd = args.episode_usd
    dry = getattr(args, 'dry_run', False)
    if not dry and llm.cost_usd(config.model, {'input_tokens': 1}) is None:
        raise SystemExit(f'--agent-model {config.model}: not priced in trip.llm.PRICES, so neither --budget-usd nor '
                         '--episode-usd would hold; add its prices first')
    check_output(args.output, config)
    ledger = None if dry else llm.Ledger(getattr(args, 'ledger', None) or Path(args.output) / 'ledger.jsonl',
                                         getattr(args, 'budget_usd', None))
    return config.wrap(policy, transport=config.dry_transport() if dry else None, ledger=ledger)


def check_output(output, config):
    """Refuses an output folder that already holds episode rows of anything but ``config`` (its name and version): a
    script resumes a folder by skipping the episodes written, so a run there would mix methods in one result."""
    for path in Path(output).rglob('*.json') if Path(output).is_dir() else ():
        if path.name in ('run.json', 'summary.json') or path.name.endswith('.error.json'):
            continue
        try:
            row = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(row, dict) or 'success' not in row:
            continue
        agent = row.get(ROW_KEY) or {}
        if (agent.get('method'), agent.get('version')) != (config.name, config.version):
            raise SystemExit(f'--output {output} already holds {path.name}, an episode of '
                             f'{agent.get("method") or "the policy alone"}, not of {config.name}: give a new --output')
