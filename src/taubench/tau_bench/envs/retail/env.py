# Copyright Sierra

from src.taubench.tau_bench.envs.base import Env
from src.taubench.tau_bench.envs.retail.data import load_data
from src.taubench.tau_bench.envs.retail.rules import RULES
from src.taubench.tau_bench.envs.retail.tools import ALL_TOOLS
from src.taubench.tau_bench.envs.retail.wiki import WIKI
from typing import Optional, Union, List
from src.taubench.tau_bench.envs.user import UserStrategy
from src.taubench.tau_bench.types import Task

class MockRetailDomainEnv(Env):
    def __init__(
        self,
        user_strategy: Union[str, UserStrategy] = UserStrategy.LLM,
        user_model: str = "gpt-4o",
        user_provider: Optional[str] = None,
        task_split: str = "all",
        task_index: Optional[int] = None,
        tools = ALL_TOOLS,
        model_for_api_agent: str = 'o3-mini',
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
        only_online_raw_dems: bool = False,
        online_dems_from_raw_dems: bool = False,
        qid: int = 0,
        attach_dems_to_gen_doc: bool = False,
        attach_lessons: bool = False,
        traindems = None,
        **kwargs
    ):

        match task_split:
            case "test":
                from src.taubench.tau_bench.envs.retail.tasks_test import TASKS_TEST as tasks
            case "train":
                from src.taubench.tau_bench.envs.retail.tasks_train import TASKS_TRAIN as tasks
            case "dev":
                from src.taubench.tau_bench.envs.retail.tasks_dev import TASKS_DEV as tasks
            case "all":
                from src.taubench.tau_bench.envs.retail.tasks_train import TASKS_TRAIN
                from src.taubench.tau_bench.envs.retail.tasks_dev import TASKS_DEV
                from src.taubench.tau_bench.envs.retail.tasks_test import TASKS_TEST

                tasks = TASKS_TRAIN + TASKS_DEV + TASKS_TEST
                print('using all tasks')
            case _:
                raise ValueError(f"Unknown task split: {task_split}")
            
        #print('update in mock retail', update)
        super().__init__(
            data_load_func=load_data,
            tools=tools,
            tasks=tasks,
            wiki=WIKI,
            rules=RULES,
            user_strategy=user_strategy,
            user_model=user_model,
            user_provider=user_provider,
            task_index=task_index,
            model_for_api_agent = model_for_api_agent,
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
            only_online_raw_dems = only_online_raw_dems,
            online_dems_from_raw_dems = online_dems_from_raw_dems,
            qid = qid,
            attach_dems_to_gen_doc = attach_dems_to_gen_doc,
            attach_lessons = attach_lessons,
            traindems = traindems

        )
        self.terminate_tools = ["transfer_to_human_agents"]
