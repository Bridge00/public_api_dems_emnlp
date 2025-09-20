from dotenv import load_dotenv
import json, os
from src.CRMArena.crm_sandbox.agents import ChatAgent, ToolCallAgent
from src.CRMArena.crm_sandbox.agents.utils import BEDROCK_MODELS_MAP, TOGETHER_MODELS_MAP, VERTEX_MODELS_MAP
from src.CRMArena.crm_sandbox.data.assets import TASKS_NATURAL, SCHEMA
from src.CRMArena.crm_sandbox.env.env import ChatEnv, ToolEnv
from src.CRMArena.crm_sandbox.env import TOOLS, TOOLS_FULL
import traceback
import argparse
from datetime import datetime
from utils.utils import getFolderName
from utils.doc_gen import train_test_split_by_api
import time
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from tqdm import tqdm
from functools import partial


  # for idx,task in selected_tasks.items():
def _run(idx: int, selected_tasks: dict, env: ToolEnv, ckpt_path, lock, args):
    #print('in run')
    with lock:
        data_res = []
        tasks_done = []
        if os.path.exists(ckpt_path):
            with open(ckpt_path, "r") as f:
                data_res = json.load(f)
                tasks_done = [data["task_id"] for data in data_res]
        if idx in tasks_done:
            print(idx, 'already done')
            return 0
    task = selected_tasks[idx]
    if args.agent_strategy in ["act", "react"]:
        agent = ChatAgent(
            model=args.model_agent,
            schema_obj=SCHEMA,
            eval_mode=args.agent_eval_mode,
            max_turns=args.max_turns,
            strategy=args.agent_strategy,
            provider=args.llm_provider
        )
    else:
        #print('in tool call agent')
        agent = ToolCallAgent(
            model=args.model_agent,
            tools=env.tools_info,
            schema_obj=SCHEMA,
            eval_mode=args.agent_eval_mode,
            max_turns=args.max_turns,
            strategy=args.agent_strategy,
            provider=args.llm_provider
        )
    print(f"Running task {idx}")
    try:
        reward = agent.act(
            env,
            idx
        )
        result = {
            "task_id": idx,
            "task_type": task["task"],
            "gt_answer": task["answer"],
            "reward": reward,
            "agent_info": agent.info,
            "traj": agent.get_messages(),
        }
    except Exception as e:
        traceback.print_exc()
        result = {
            "task_id": idx,
            "task_type": task["task"],
            "gt_answer": task["answer"],
            "reward": 0,
            "agent_info": {
                "source": "api",
                "content": "Error: " + str(e)
            },
            "traj": agent.get_messages(),
        }
    print(
        "✅" if result["reward"] == 1 else "❌",
        f"task_id={idx}"
    )
    print("-----")
    # data_res = []
    with lock:
        if os.path.exists(ckpt_path):
            with open(ckpt_path, "r") as f:
                data_res = json.load(f)
        with open(ckpt_path, "w") as f:
            json.dump(data_res + [result], f, indent=2)
    
    time.sleep(1)
    print(idx, 'completed')
    return 0

import tiktoken
def getNumInputTokens(model, dems):
    
    enc = tiktoken.encoding_for_model(model)
    return  len(enc.encode(str(dems)))


def run(lock):
    print('in run')
    # if not os.path.exists(args.log_dir):
    #     print(args.log_dir)
    #     os.makedirs(args.log_dir)
    
    folder = os.path.join(os.getenv("SIMULATION_BASE_DIR"), 'crmarena', f'{args.model_agent}_for_api_agent')

    params_dict_ = {

        'dataset_name' : 'crmarena',
        'model_for_api_agent' : args.model_agent,
        'online_dems_from_raw_dems' : args.online_dems_from_raw_dems,
        'use_gt_doc' : args.use_gt_doc,
        'include_examples_in_gt_doc' : args.include_examples_in_gt_doc,
        'seed_of_gen_doc' : args.seed_of_gen_doc,
        'numberOfDems' : args.numberOfDems,
        'model_of_gen_doc' : args.model_of_gen_doc,
        'raw_dems' : args.raw_dems,
        'use_online_raw_dems' : args.use_online_raw_dems,
        'attach_dems_to_gen_doc' : args.attach_dems_to_gen_doc,
        'attach_lessons' : args.attach_lessons,
        'update' : args.update,
        'initial_generate_with_online' : args.initial_generate_with_online,
        'max_tokens_of_gen_doc' : 4096,
        'use_val' : args.use_val,
        'redo_gen' : args.redo_gen

    }

    traindems, testdems = train_test_split_by_api('crmarena', test_size=0.3, random_state=args.seed_of_gen_doc)
    # import random
    # x = []
    # for func in traindems:
    #     if len(traindems[func]) >= 5:
    #         random.seed(args.seed_of_gen_doc)
    #         sampled_dems = random.sample(traindems[func], 5)
    #         for index, dem in enumerate(sampled_dems):
    #             history_length = len(sampled_dems[index]['Conversation History/Previous Steps'])
    #             sampled_dems[index]['Conversation History/Previous Steps'] = dem['Conversation History/Previous Steps'][max(-1*history_length, -3)::]
    #         x.append(sampled_dems)

    # print(getNumInputTokens('o3-mini', x))

    if args.use_val:
        filter_dems = traindems
    else:
        filter_dems = testdems
        print('using test queries')
    filter_qs = list(set([dem["Overall Task/Query"] for func_name in filter_dems for dem in filter_dems[func_name]] ))
    print(len(filter_qs))
    
    print('traindems', len(traindems))

    folder = getFolderName(base_folder=folder, **params_dict_)

    print('folder is ', folder)
    
    os.makedirs(folder, exist_ok=True)

    
    #ckpt_path = f"{args.log_dir}/results_{args.model_agent}_{args.agent_strategy}_{args.task_category}.json"
    ckpt_path = os.path.join(folder, f'{args.seed_of_gen_doc}{"_trainq" if args.use_val else ""}.json')
    if args.task_category == "all":
        
        #selected_tasks = TASKS_NATURAL
        selected_tasks = [task for task in TASKS_NATURAL if task['query'] in filter_qs]

    elif "," in args.task_category:
        selected_tasks = [task for task in TASKS_NATURAL if task["task"] in args.task_category.split(",")]
    else:
        selected_tasks = [task for task in TASKS_NATURAL if task["task"] == args.task_category]
    print(f"Loaded {len(selected_tasks)} tasks")
    start_time = datetime.now()
    print(f"Starting evaluation at {start_time}")
    selected_tasks = {t['idx']: t for t in selected_tasks}
    if args.agent_strategy in ["act", "react"]:
        env = ChatEnv(tasks=selected_tasks)
    elif args.agent_strategy == "tool_call":
        env = ToolEnv(tools=TOOLS, 
                      tasks=selected_tasks,
                      model_for_api_agent=args.model_agent,
                        model_of_gen_doc = args.model_of_gen_doc,
                        max_tokens_of_gen_doc = args.max_tokens_of_gen_doc,
                        numberOfDems = args.numberOfDems,
                        seed_of_gen_doc = args.seed_of_gen_doc,
                        use_gt_doc = args.use_gt_doc,
                        raw_dems = args.raw_dems,
                        include_examples_in_gt_doc = args.include_examples_in_gt_doc,
                        includeParamsExplicitly_gen_doc = args.includeParamsExplicitly_gen_doc,
                        redo_gen = args.redo_gen,
                        use_val = args.use_val,
                        initial_generate_with_online = args.initial_generate_with_online,
                        update = args.update,
                        use_online_raw_dems = args.use_online_raw_dems,
                        online_dems_from_raw_dems = args.online_dems_from_raw_dems,
                        qid = args.qid,
                        attach_dems_to_gen_doc = args.attach_dems_to_gen_doc,
                        attach_lessons = args.attach_lessons,
                        traindems=traindems
                    )
    elif args.agent_strategy == "tool_call_flex":
        env = ToolEnv(tools=TOOLS_FULL, 
                      tasks=selected_tasks,
                    model_of_gen_doc = args.model_of_gen_doc,
                    max_tokens_of_gen_doc = args.max_tokens_of_gen_doc,
                    numberOfDems = args.numberOfDems,
                    seed_of_gen_doc = args.seed_of_gen_doc,
                    use_gt_doc = args.use_gt_doc,
                    raw_dems = args.raw_dems,
                    include_examples_in_gt_doc = args.include_examples_in_gt_doc,
                    includeParamsExplicitly_gen_doc = args.includeParamsExplicitly_gen_doc,
                    redo_gen = args.redo_gen,
                    use_val = args.use_val,
                    initial_generate_with_online = args.initial_generate_with_online,
                    update = args.update,
                    use_online_raw_dems = args.use_online_raw_dems,
                    online_dems_from_raw_dems = args.online_dems_from_raw_dems,
                    attach_dems_to_gen_doc = args.attach_dems_to_gen_doc,
                    attach_lessons = args.attach_lessons,
                    traindems=traindems
                    )
    
  

    # with ThreadPoolExecutor(max_workers=10) as executor:
    #     executor.map(_run, list(selected_tasks.keys()))
        # results.extend(res)

    # with multiprocessing.Pool(processes=10) as pool:
    #     executor.map(_run, list(selected_tasks.keys()))
    task_keys = list(selected_tasks.keys())

    fixed_args_run = partial(_run, selected_tasks=selected_tasks, env=env, ckpt_path=ckpt_path, lock=lock, args=args)

    with multiprocessing.Pool(processes=5) as pool:
        list(tqdm(pool.imap_unordered(fixed_args_run, task_keys), total=len(task_keys), desc="Running tasks"))

    end_time = datetime.now()
    print(f"Finished evaluation at {end_time}")
    
if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_agent",
        type=str,
        help="The model to use for the agent",
        default="o3-mini",
        choices = ["o1-mini", "gpt-4o", "gpt-4-turbo"].extend(BEDROCK_MODELS_MAP.keys()),
    )
    parser.add_argument(
        "--agent_strategy",
        type=str,
        default="tool_call",
        choices=["tool_call", "act", "react", "tool_call_flex"],
    )
    parser.add_argument(
        "--agent_eval_mode",
        type=str,
        default="default",
        choices=["default", "aided"],
    )
    parser.add_argument(
        "--llm_provider",
        type=str,
        default="bedrock",
        choices=["bedrock", "together_ai", "openai", "vertex_ai"]
    )
    parser.add_argument(
        "--task_category",
        type=str,
        default="all",
        choices=["handle_time", "transfer_count", "knowledge_qa", "best_region_identification", "case_routing", "named_entity_disambiguation", "policy_violation_identification", "top_issue_identification", "monthly_trend_analysis", "all"],
        help="The category of tasks to evaluate (comma separated)",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=5
    )
    parser.add_argument("--log_dir", type=str, default="logs")

    parser.add_argument("--model_of_gen_doc", '-m', type=str, default="gpt-4o")
    parser.add_argument("--max_tokens_of_gen_doc", type=int, default=4096)
    parser.add_argument("--numberOfDems", '-nD', type=int, default=5)
    parser.add_argument("--seed_of_gen_doc", '-seed', type=int, default=2003)
    parser.add_argument("--use_gt_doc", action="store_true")
    parser.add_argument("--raw_dems", action="store_true")
    parser.add_argument("--include_examples_in_gt_doc", action="store_true")
    parser.add_argument("--use_tool_retrieval", action="store_true")
    parser.add_argument("--includeParamsExplicitly_gen_doc", type=int, default=1)
    parser.add_argument("--redo_gen", action="store_true")
    parser.add_argument("--use_val", action="store_true")
    parser.add_argument("--initial_generate_with_online", "-igo", action="store_true")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--use_online_raw_dems", action="store_true")
    parser.add_argument("--online_dems_from_raw_dems", action="store_true")
    parser.add_argument("--qid", type=int, default=1)
    parser.add_argument("--attach_dems_to_gen_doc", action="store_true")
    parser.add_argument("--attach_lessons", action="store_true")
    parser.add_argument("--reasoning_effort", type=str, default='medium')
    args = parser.parse_args()
    #args.model_of_gen_doc = 'gpt-4o'
    #args.model
    print(args)

    manager = multiprocessing.Manager()
    lock = manager.Lock()

    run(lock)
    