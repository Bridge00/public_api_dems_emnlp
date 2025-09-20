# Copyright Sierra

import os
import json
import random
import traceback
from math import comb
import multiprocessing
from typing import List, Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from src.taubench.tau_bench.envs import get_env
from src.taubench.tau_bench.agents.base import Agent
from src.taubench.tau_bench.types import EnvRunResult, RunConfig
from litellm import provider_list
from src.taubench.tau_bench.envs.user import UserStrategy
from dotenv import load_dotenv
from scripts.doc_gen import train_test_split_by_api
import os
from utils.utils import getFolderName
load_dotenv()

def run(config: RunConfig) -> List[EnvRunResult]:
    assert config.env in ["retail", "airline"], "Only retail and airline envs are supported"
    assert config.model_provider in provider_list, "Invalid model provider"
    assert config.user_model_provider in provider_list, "Invalid user model provider"
    assert config.agent_strategy in ["tool-calling", "act", "react", "few-shot"], "Invalid agent strategy"
    assert config.task_split in ["train", "test", "dev", "all"], "Invalid task split"
    assert config.user_strategy in [item.value for item in UserStrategy], "Invalid user strategy"

    random.seed(config.seed)
    time_str = datetime.now().strftime("%m%d%H%M%S")

    params_dict_ = {

        'dataset_name' : 'taubench',
        'model_for_api_agent' : config.model,
        'online_dems_from_raw_dems' : config.online_dems_from_raw_dems,
        'use_gt_doc' : config.use_gt_doc,
        'include_examples_in_gt_doc' : config.include_examples_in_gt_doc,
        'seed_of_gen_doc' : config.seed_of_gen_doc,
        'numberOfDems' : config.numberOfDems,
        'model_of_gen_doc' : config.model_of_gen_doc,
        'raw_dems' : config.raw_dems,
        'use_online_raw_dems' : config.use_online_raw_dems,
        'attach_dems_to_gen_doc' : config.attach_dems_to_gen_doc,
        'attach_lessons' : config.attach_lessons,
        'update' : config.update,
        'initial_generate_with_online' : config.initial_generate_with_online,
        'max_tokens_of_gen_doc' : 4096,
        'use_val' : config.use_val,
        'redo_gen' : config.redo_gen

    }

    folder = os.path.join(os.getenv("SIMULATION_BASE_DIR"), 'taubench', f'{config.model}_for_api_agent')

    folder = getFolderName(base_folder=folder, **params_dict_)

    print('folder is ', folder)
    
    os.makedirs(folder, exist_ok=True)

    #ckpt_path = f"{folder}/{config.agent_strategy}-{config.model.split('/')[-1]}-{config.temperature}_range_{config.start_index}-{config.end_index}_user-{config.user_model}-{config.user_strategy}_{time_str}{'_trainq' if config.use_val else ''}.json"
    #ckpt_path = os.path.join(folder, f'all_results{"_trainq" if config.use_val else ""}.json')
    ckpt_path = os.path.join(folder, f'{config.seed_of_gen_doc}{"_trainq" if config.use_val else ""}.json')
    traindems, testdems = train_test_split_by_api('taubench', test_size=0.3, random_state=config.seed_of_gen_doc)
    #print(type(traindems))
    # if not os.path.exists(config.log_dir):
    #     os.makedirs(config.log_dir)
    print('config update', config.update)
    #return 0

    print(f"Loading user with strategy: {config.user_strategy}")
    env = get_env(
        config.env,
        user_strategy=config.user_strategy,
        user_model=config.user_model,
        user_provider=config.user_model_provider,
        task_split=config.task_split,
        model_for_api_agent = config.model,
        model_of_gen_doc = config.model_of_gen_doc,
        max_tokens_of_gen_doc = config.max_tokens_of_gen_doc,
        numberOfDems = config.numberOfDems,
        seed_of_gen_doc = config.seed_of_gen_doc,
        use_gt_doc = config.use_gt_doc,
        raw_dems = config.raw_dems,
        include_examples_in_gt_doc = config.include_examples_in_gt_doc,
        includeParamsExplicitly_gen_doc = config.includeParamsExplicitly_gen_doc,
        redo_gen = config.redo_gen,
        use_val = config.use_val,
        initial_generate_with_online = config.initial_generate_with_online,
        update = config.update,
        use_online_raw_dems = config.use_online_raw_dems,
        online_dems_from_raw_dems = config.online_dems_from_raw_dems,
        qid = config.qid,
        attach_dems_to_gen_doc = config.attach_dems_to_gen_doc,
        attach_lessons = config.attach_lessons,
        traindems = traindems
    )
    agent = agent_factory(
        tools_info=env.tools_info,
        wiki=env.wiki,
        config=config,
    )
    end_index = (
        len(env.tasks) if config.end_index == -1 else min(config.end_index, len(env.tasks))
    )
    results: List[EnvRunResult] = []
    lock = multiprocessing.Lock()

    # if config.task_ids and len(config.task_ids) > 0:
    #     print(f"Running tasks {config.task_ids} (checkpoint path: {ckpt_path})")
    # else:
    #     print(
    #         f"Running tasks {config.start_index} to {end_index} (checkpoint path: {ckpt_path})"
    # )

    # if True:
    #     return []

    for i in range(config.num_trials):
        if config.task_ids and len(config.task_ids) > 0:
            idxs = config.task_ids
        else:
            idxs = list(range(config.start_index, end_index))
        # if config.shuffle:
        #     random.shuffle(idxs)
        #print('num ids', len(idxs))
        def _run(idx: int) -> EnvRunResult:
            
            isolated_env = get_env(
                config.env,
                user_strategy=config.user_strategy,
                user_model=config.user_model,
                task_split=config.task_split,
                user_provider=config.user_model_provider,
                task_index=idx,
                model_for_api_agent = config.model,
                model_of_gen_doc = config.model_of_gen_doc,
                max_tokens_of_gen_doc = config.max_tokens_of_gen_doc,
                numberOfDems = config.numberOfDems,
                seed_of_gen_doc = config.seed_of_gen_doc,
                use_gt_doc = config.use_gt_doc,
                raw_dems = config.raw_dems,
                include_examples_in_gt_doc = config.include_examples_in_gt_doc,
                includeParamsExplicitly_gen_doc = config.includeParamsExplicitly_gen_doc,
                redo_gen = config.redo_gen,
                use_val = config.use_val,
                initial_generate_with_online = config.initial_generate_with_online,
                update = config.update,
                use_online_raw_dems = config.use_online_raw_dems,
                online_dems_from_raw_dems = config.online_dems_from_raw_dems,
                qid = config.qid,
                attach_dems_to_gen_doc = config.attach_dems_to_gen_doc,
                attach_lessons = config.attach_lessons,
                traindems=traindems,
                tools_available=env.tools_available,
                tools_available_info=env.tools_available_info
            )

            print(f"Running task {idx}")
            try:
                res = agent.solve(
                    env=isolated_env,
                    task_index=idx,
                )
                result = EnvRunResult(
                    task_id=idx,
                    reward=res.reward,
                    info=res.info,
                    traj=res.messages,
                    trial=i,
                )
            except Exception as e:
                result = EnvRunResult(
                    task_id=idx,
                    reward=0.0,
                    info={"error": str(e), "traceback": traceback.format_exc()},
                    traj=[],
                    trial=i,
                )
            print(
                "✅" if result.reward == 1 else "❌",
                f"task_id={idx}",
                result.info,
            )
            print("-----")
            with lock:
                data = []
                if os.path.exists(ckpt_path):
                    with open(ckpt_path, "r") as f:
                        data = json.load(f)
                with open(ckpt_path, "w") as f:
                    json.dump(data + [result.model_dump()], f, indent=2)
            return result
        
        with ThreadPoolExecutor(max_workers=config.max_concurrency) as executor:
            res = list(executor.map(_run, idxs))
            results.extend(res)

    display_metrics(results)

    with open(ckpt_path, "w") as f:
        json.dump([result.model_dump() for result in results], f, indent=2)
        print(f"\n📄 Results saved to {ckpt_path}\n")
    return results


def agent_factory(
    tools_info: List[Dict[str, Any]], wiki, config: RunConfig
) -> Agent:
    if config.agent_strategy == "tool-calling":
        # native tool calling
        from src.taubench.tau_bench.agents.tool_calling_agent import ToolCallingAgent

        return ToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            temperature=config.temperature,
        )
    elif config.agent_strategy == "act":
        # `act` from https://arxiv.org/abs/2210.03629
        from src.taubench.tau_bench.agents.chat_react_agent import ChatReActAgent

        return ChatReActAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            use_reasoning=False,
            temperature=config.temperature,
        )
    elif config.agent_strategy == "react":
        # `react` from https://arxiv.org/abs/2210.03629
        from src.taubench.tau_bench.agents.chat_react_agent import ChatReActAgent

        return ChatReActAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            use_reasoning=True,
            temperature=config.temperature,
        )
    elif config.agent_strategy == "few-shot":
        from src.taubench.tau_bench.agents.few_shot_agent import FewShotToolCallingAgent
        assert config.few_shot_displays_path is not None, "Few shot displays path is required for few-shot agent strategy"
        with open(config.few_shot_displays_path, "r") as f:
            few_shot_displays = [json.loads(line)["messages_display"] for line in f]

        return FewShotToolCallingAgent(
            tools_info=tools_info,
            wiki=wiki,
            model=config.model,
            provider=config.model_provider,
            few_shot_displays=few_shot_displays,
            temperature=config.temperature,
        )
    else:
        raise ValueError(f"Unknown agent strategy: {config.agent_strategy}")


def display_metrics(results: List[EnvRunResult]) -> None:
    def is_successful(reward: float) -> bool:
        return (1 - 1e-6) <= reward <= (1 + 1e-6)

    num_trials = len(set([r.trial for r in results]))
    rewards = [r.reward for r in results]
    avg_reward = sum(rewards) / len(rewards)
    # c from https://arxiv.org/pdf/2406.12045
    c_per_task_id: dict[int, int] = {}
    for result in results:
        if result.task_id not in c_per_task_id:
            c_per_task_id[result.task_id] = 1 if is_successful(result.reward) else 0
        else:
            c_per_task_id[result.task_id] += 1 if is_successful(result.reward) else 0
    pass_hat_ks: dict[int, float] = {}
    for k in range(1, num_trials + 1):
        sum_task_pass_hat_k = 0
        for c in c_per_task_id.values():
            sum_task_pass_hat_k += comb(c, k) / comb(num_trials, k)
        pass_hat_ks[k] = sum_task_pass_hat_k / len(c_per_task_id)
    print(f"🏆 Average reward: {avg_reward}")
    print("📈 Pass^k")
    for k, pass_hat_k in pass_hat_ks.items():
        print(f"  k={k}: {pass_hat_k}")
