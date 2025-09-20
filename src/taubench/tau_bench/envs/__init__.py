# Copyright Sierra

from typing import Optional, Union
from src.taubench.tau_bench.envs.base import Env
from src.taubench.tau_bench.envs.user import UserStrategy
from src.taubench.tau_bench.envs.retail.tools import ALL_TOOLS

def get_env(
    env_name: str,
    user_strategy: Union[str, UserStrategy],
    user_model: str,
    task_split: str,
    user_provider: Optional[str] = None,
    task_index: Optional[int] = None,
    tools = ALL_TOOLS,
    model_for_api_agent: str= 'o3-mini',
    model_of_gen_doc: str = "gpt-4o-mini",
    max_tokens_of_gen_doc:int = 4096,
    numberOfDems: int = 1,
    seed_of_gen_doc: int = 1,
    use_gt_doc: bool = False,
    raw_dems: bool = False,
    include_examples_in_gt_doc: bool = False,
    includeParamsExplicitly_gen_doc: bool = True,
    redo_gen: bool = False,
    use_val: bool = False,
    initial_generate_with_online: bool = False,
    update: bool = False,
    use_online_raw_dems: bool = False,
    online_dems_from_raw_dems: bool = False,
    qid: int = 0,
    attach_dems_to_gen_doc: bool = False,
    attach_lessons: bool = False,
    traindems = None,
    **kwargs,

) -> Env:
    if env_name == "retail":
        from src.taubench.tau_bench.envs.retail import MockRetailDomainEnv
        #print('traindems for retail', traindems.keys())

        return MockRetailDomainEnv(
            user_strategy=user_strategy,
            user_model=user_model,
            task_split=task_split,
            user_provider=user_provider,
            task_index=task_index,
            tools = tools,
            model_for_api_agent=model_for_api_agent,
            model_of_gen_doc = model_of_gen_doc,
            max_tokens_of_gen_doc = max_tokens_of_gen_doc,
            numberOfDems = numberOfDems,
            seed_of_gen_doc = seed_of_gen_doc,
            use_gt_doc = use_gt_doc,
            raw_dems = raw_dems,
            include_examples_in_gt_doc = include_examples_in_gt_doc,
            includeParamsExplicitly_gen_doc = includeParamsExplicitly_gen_doc,
            redo_gen = redo_gen,
            use_val = use_val,
            initial_generate_with_online = initial_generate_with_online,
            update = update,
            use_online_raw_dems = use_online_raw_dems,
            online_dems_from_raw_dems = online_dems_from_raw_dems,
            qid = qid,
            attach_dems_to_gen_doc = attach_dems_to_gen_doc,
            attach_lessons = attach_lessons,
            traindems=traindems
        
        )
    elif env_name == "airline":
        from src.taubench.tau_bench.envs.airline import MockAirlineDomainEnv

        return MockAirlineDomainEnv(
            user_strategy=user_strategy,
            user_model=user_model,
            task_split=task_split,
            user_provider=user_provider,
            task_index=task_index,

            
            model_of_gen_doc = model_of_gen_doc,
            max_tokens_of_gen_doc = max_tokens_of_gen_doc,
            numberOfDems = numberOfDems,
            seed_of_gen_doc = seed_of_gen_doc,
            use_gt_doc = use_gt_doc,
            raw_dems = raw_dems,
            include_examples_in_gt_doc = include_examples_in_gt_doc,
            includeParamsExplicitly_gen_doc = includeParamsExplicitly_gen_doc,
            redo_gen = redo_gen,
            use_val = use_val,
            initial_generate_with_online = initial_generate_with_online,
            update = update,
            use_online_raw_dems = use_online_raw_dems,
            online_dems_from_raw_dems = online_dems_from_raw_dems,
            qid = qid,
            attach_dems_to_gen_doc = attach_dems_to_gen_doc,
            attach_lessons = attach_lessons,
            traindems=traindems
        )
    else:
        raise ValueError(f"Unknown environment: {env_name}")
