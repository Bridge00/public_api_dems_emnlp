# Copyright Sierra

from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Union

RESPOND_ACTION_NAME = "respond"
RESPOND_ACTION_FIELD_NAME = "content"


class Action(BaseModel):
    name: str
    kwargs: Dict[str, Any]


class Task(BaseModel):
    user_id: str
    actions: List[Action]
    instruction: str
    outputs: List[str]


class RewardOutputInfo(BaseModel):
    r_outputs: float
    outputs: Dict[str, bool]


class RewardActionInfo(BaseModel):
    r_actions: float
    gt_data_hash: str


class RewardResult(BaseModel):
    reward: float
    info: Union[RewardOutputInfo, RewardActionInfo]
    actions: List[Action]


class SolveResult(BaseModel):
    reward: float
    messages: List[Dict[str, Any]]
    info: Dict[str, Any]
    total_cost: Optional[float] = None


class EnvInfo(BaseModel):
    task: Task
    source: Optional[str] = None
    user_cost: Optional[float] = None
    reward_info: Optional[RewardResult] = None


class EnvResponse(BaseModel):
    observation: str
    reward: float
    done: bool
    info: EnvInfo


class EnvResetResponse(BaseModel):
    observation: str
    info: EnvInfo


class EnvRunResult(BaseModel):
    task_id: int
    reward: float
    info: Dict[str, Any]
    traj: List[Dict[str, Any]]
    trial: int


class RunConfig(BaseModel):
    model_provider: str
    user_model_provider: str
    model: str
    user_model: str = "gpt-4o"
    num_trials: int = 1
    env: str = "retail"
    agent_strategy: str = "tool-calling"
    temperature: float = 0.0
    task_split: str = "test"
    start_index: int = 0
    end_index: int = -1
    task_ids: Optional[List[int]] = None
    log_dir: str = "results"
    max_concurrency: int = 1
    seed: int = 10
    shuffle: int = 0
    user_strategy: str = "llm"
    few_shot_displays_path: Optional[str] = None
    model_of_gen_doc: str = "gpt-4o-mini"
    max_tokens_of_gen_doc:int = 4096
    numberOfDems: int = 1
    seed_of_gen_doc: int = 1
    use_gt_doc: bool = False
    raw_dems: bool = False
    include_examples_in_gt_doc: bool = False
    use_tool_retrieval: bool = False
    includeParamsExplicitly_gen_doc: bool = True
    redo_gen: bool = False
    use_val: bool = False
    initial_generate_with_online: bool = False
    update: bool = False
    use_online_raw_dems: bool = False
    online_dems_from_raw_dems: bool = False
    qid: int = 0
    attach_dems_to_gen_doc: bool = False
    attach_lessons: bool = False

#     parser.add_argument("--only_online_raw_dems", action="store_true")
# parser.add_argument("--online_dems_from_raw_dems", action="store_true")
# parser.add_argument("--qid", type=int, default=1)
# parser.add_argument("--attach_dems_to_gen_doc", action="store_true")
