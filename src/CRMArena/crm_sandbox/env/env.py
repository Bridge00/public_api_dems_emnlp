import random
from typing import Any, Callable, Dict, List, Type, Optional, Set, Union, Tuple
from src.CRMArena.crm_sandbox.env.connect_sandbox import SalesforceConnector
from concurrent.futures import ThreadPoolExecutor
from src.CRMArena.crm_sandbox.agents.utils import get_all_metrics
# from scripts.agent_system.src.taubench.tau_bench.envs.base import getInfo

from utils.utils import getInfo




class ChatEnv(object):
    def __init__(
        self,
        tasks: List[Dict],
        task_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.tasks = tasks
        if task_index is not None:
            self.task_index = task_index
        else:
            self.task_index = random.choice(list(tasks.keys()))
        self.task = tasks[self.task_index]
        self.actions: List = []
        self.sf_connector = SalesforceConnector()

    def reset(self, task_index: int = 0):
        self.task = self.tasks[task_index]
        self.actions = []
        initial_observation, metadata = self.task.get("query", ""), self.task.get("metadata", "")
        return initial_observation, metadata
        

    def step(self, action):
        self.actions.append(action)
        reward = 0
        done = False
        info = {}
        if action["name"] == "execute":
            result, status = self.sf_connector.run_query(action["content"])
            observation = result
            if status == 0:
                info["end_reason"] = {
                    "source": "agent",
                    "message": "SOQL/SOSL query error",
                    "content":  observation
                }
            else:
                info["observation_size"] = len(result)
        elif action["name"] == "submit":
            observation = "DONE"
            done = True
            info["end_reason"] = {
                "source": "agent",
                "message": "Submit action",
                "content":  action["content"]
            }
            reward = self.calculate_reward()
        print("Observation:", observation)
        info["agent_actions"] = self.actions
        return str(observation), reward, done, info

    def calculate_reward(self, is_end=False) -> float:
        proposed_answer = self.actions[-1]["content"]
        gt_answer = self.task["answer"]
        if gt_answer == None:
            gt_answer = "None"
        reward = 0
        print(gt_answer, "||", proposed_answer)
        if self.task["reward_metric"] == "exact_match":
            
            if proposed_answer == gt_answer:
                reward = 1
        elif self.task["reward_metric"] == "fuzzy_match":
            reward = get_all_metrics(proposed_answer, gt_answer)
        return reward
        
            
class ToolEnv(object):
    def __init__(
        self,
        tools: List[Callable],
        tasks: List[Dict],
        task_index: Optional[int] = None,

        model_for_api_agent: str ='o3-mini',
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
        **kwargs
    ) -> None:
        super().__init__()
        self.tasks = tasks
        if task_index is not None:
            self.task_index = task_index
        else:
            self.task_index = random.choice(list(tasks.keys()))
        print(self.task_index, 'len tasks', len(self.tasks))
        self.task = tasks[self.task_index]
        self.actions: List = []
        self.sf_connector = SalesforceConnector()
        
        self.tools = tools

        self.tools_available = kwargs.get('tools_available', [])
        self.tools_available_info = kwargs.get('tools_available_info', [])

        if self.tools_available == []:
            for tool in tools:
                
                info = getInfo(tool=tool, dataset='crmarena',
                            model_of_gen_doc= model_of_gen_doc,
                            max_tokens_of_gen_doc = max_tokens_of_gen_doc,
                            numberOfDems = numberOfDems,
                            seed_of_gen_doc = seed_of_gen_doc,
                            use_gt_doc = use_gt_doc,
                            raw_dems = raw_dems,
                            include_examples_in_gt_doc = include_examples_in_gt_doc,
                            includeParamsExplicitly_gen_doc = includeParamsExplicitly_gen_doc,
                            redo_gen = redo_gen,
                            initial_generate_with_online = initial_generate_with_online,
                            update = update,
                            use_online_raw_dems = use_online_raw_dems,
                            online_dems_from_raw_dems = online_dems_from_raw_dems,
                            attach_dems = attach_dems_to_gen_doc,
                            attach_lessons = attach_lessons,
                            traindems=traindems,
                            model_for_api_agent=model_for_api_agent
                        )
                #print('info from getInfo', info)
                if info is not None:
                    tool.__info__ = info
                    #print('tool info', tool.get_info()["function"]["description"])
                    print(tool.__info__)
                    self.tools_available.append(tool)
                    self.tools_available_info.append(info)
        print('tools available', self.tools_available)

        self.tools_dict = {tool.__name__: tool for tool in tools}

        self.tools_info = self.tools_available_info
        print(self.tools_info)

    def reset(self, task_index: int = 0):
        self.task = self.tasks[task_index]
        self.actions = []
        initial_observation, metadata = self.task.get("query", ""), self.task.get("metadata", "")
        return initial_observation, metadata
        

    def step(self, action):
        self.actions.append(action)
        reward = 0
        done = False
        info = {}
        
        if action["name"] in self.tools_dict:
            observation = "DONE"
            if action["name"] == "submit":
                done = True
                info["end_reason"] = {
                    "source": "agent",
                    "message": "Submit action",
                    "content":  action["arguments"]["content"]
                }
                reward = self.calculate_reward()
            else:
                try:
                    observation = self.tools_dict[action["name"]](
                        **action["arguments"], sf_connector=self.sf_connector
                    )
                except Exception as e:
                    observation = f"Error: {e}"
                reward, done = 0, False
                info["end_reason"] = {
                    "source": "tool",
                    "message": f"tool_call error: {action['name']}",
                    "content":  observation
                }
        else:
            observation = f"Unknown action {action['name']}"
            reward, done = 0, False
            info["end_reason"] = {
                "source": "agent",
                "message": f"Invalid tool: {action['name']}",
                "content":  observation
            }

        print("Observation:", observation, flush=True)
        info["agent_actions"] = self.actions
        return str(observation), reward, done, info

    def calculate_reward(self, is_end=False) -> float:
        proposed_answer = self.actions[-1]["arguments"]["content"]
        gt_answer = self.task["answer"]
        if gt_answer == None:
            gt_answer = "None"
        reward = 0
        print(gt_answer, "||", proposed_answer)
        if self.task["reward_metric"] == "exact_match":
            
            if proposed_answer == gt_answer:
                reward = 1
        elif self.task["reward_metric"] == "fuzzy_match":
            reward = get_all_metrics(proposed_answer, gt_answer)
        return reward
