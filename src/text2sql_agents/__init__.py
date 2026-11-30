"""LLM agents: single-agent baseline (Soham); two-agent pipeline (Nolan)."""

from .single_agent import SingleAgentConfig, SingleAgentSystem
from .sql_extraction import extract_sql
from .two_agent import TwoAgentConfig, TwoAgentSystem

__all__ = ["SingleAgentConfig", "SingleAgentSystem", "TwoAgentConfig",
           "TwoAgentSystem", "extract_sql"]


def build(args) -> TwoAgentSystem:
    """Factory for scripts/run_eval.py --system-module text2sql_agents:build."""
    from text2sql_compiler import TRCCompiler
    from text2sql_llm import GenerationParams, OpenAICompatibleClient

    llm = OpenAICompatibleClient(base_url=args.llm_base_url, model=args.llm_model)
    params = GenerationParams(temperature=args.temperature, top_p=args.top_p,
                              max_new_tokens=args.max_new_tokens,
                              seed=args.seed if args.seed is not None else 0)
    config = TwoAgentConfig(
        schema_token_budget=args.schema_token_budget,
        schema_top_k=args.schema_top_k,
        params=params,
        max_view_repairs=int(args.system_options.get("max_view_repairs", 16)),
    )
    compiler = TRCCompiler()
    return TwoAgentSystem(llm, config, compiler)
