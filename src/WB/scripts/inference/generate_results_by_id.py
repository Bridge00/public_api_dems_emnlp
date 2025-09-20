import pandas as pd
import argparse
import warnings
import sys
import os
import ast
from dotenv import load_dotenv
import os
load_dotenv()
project_root = os.path.abspath(os.path.curdir)
sys.path.append(project_root)
print(project_root)
from scripts.agent_system.src.WB.src.evals.utils import AVAILABLE_LLMS,  calculate_metrics, filterForTestSet, generate_results_by_qid
from scripts.agent_system.src.doc_gen import getDemonstrations, train_test_split_by_api, getOnlineDems
warnings.filterwarnings("ignore")  # suppress langchain deprecation warnings
from scripts.agent_system.src.utils import getFolderName

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_name",
    type=str,
    help="model name. Must be one of " + ", ".join(AVAILABLE_LLMS),
    required=True,
)
parser.add_argument(
    "--queries_path",
    type=str,
    help="path to queries and answers csv. By default these are stored in data/processed/queries_and_answers/",
    required=True,
)

parser.add_argument(
    "--toolkits",
    action="append",
    nargs="*",
    help="toolkits to be used for generating answers. By default all toolkits are used: 'email', 'calendar', 'analytics', 'project_management', 'customer_relationship_manager'",
    default=[],
)

parser.add_argument(
    "--tool_selection", type=str, help="tool selection method. Must be one of 'all', 'domains'", default="all"
)

parser.add_argument("--model_of_gen_doc", '-m', type=str, default="gpt-4o-mini")
parser.add_argument("--max_tokens_of_gen_doc", type=int, default=4096)
parser.add_argument("--numberOfDems", '-nD', type=int, default=1)
parser.add_argument("--seed_of_gen_doc", '-seed', type=int, default=1)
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
parser.add_argument("--reasoning_effort", type=str, default='medium', choices=['low', 'medium', 'high'])
parser.add_argument("--selected_dems",  action="store_true")
args = parser.parse_args()

if __name__ == "__main__":

    

    args.queries_path = os.path.join(os.getenv("WORKBENCH_DATA_DIR"), args.queries_path)
    # ground_truth = pd.read_csv(args.queries_path)
    print(args.online_dems_from_raw_dems)
    print('attach dems', args.attach_dems_to_gen_doc)
    
    traindems, testdems = train_test_split_by_api('workbench', test_size=0.3, random_state=args.seed_of_gen_doc)
    
    domain = (args.queries_path.split('/')[-1]).split('_')[0]
    
    if args.use_online_raw_dems:
        onlinedems = getOnlineDems(seed=args.seed_of_gen_doc, 
                                   domain =domain, 
                                   tool_selection=args.tool_selection, 
                                   numberOfDems=args.numberOfDems, 
                                   model_api_agent = args.model_name,
                                   model = args.model_of_gen_doc,
                                   eval_model_for_dems = args.model_of_gen_doc, 
                                   from_raw_dems=args.online_dems_from_raw_dems)
        
        args.raw_dems = args.use_online_raw_dems
    else:
        onlinedems = None
    # testq = set()
    # for api, api_dict in testdems.items():

    #     for dem in api_dict:
    #         testq.add(dem['Overall Task/Query'][0])
    
    # print(sorted(testq))
    # ground_truth = filterForTestSet(ground_truth, testset=testdems)

    #ground_truth["answer"] = ground_truth["answer"].apply(ast.literal_eval)

    queries_df = pd.read_csv(args.queries_path)

    if args.use_val:
        queries_df = filterForTestSet(queries_df, testset=traindems)
    else:
        print('filtering for test')
        queries_df = filterForTestSet(queries_df, testset=testdems)

    args.include_examples_in_gt_doc = True
    
    params_dict_ = {

        'dataset_name' : 'workbench',
        'model_for_api_agent' : args.model_name,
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
        'redo_gen' : args.redo_gen,
        'reasoning_effort' : args.reasoning_effort,
        'selected_dems' : args.selected_dems

    }

    base_folder = os.path.join(os.getenv("SIMULATION_BASE_DIR"), 'workbench', args.model_name + f'_for_api_agent')
    if args.model_name in ['o3-mini'] and args.reasoning_effort != 'medium':
        base_folder += f'_reasoning_{args.reasoning_effort}'

    print('model of gen doc', args.model_of_gen_doc)
    folder = getFolderName(base_folder=base_folder, **params_dict_)


    os.makedirs(folder, exist_ok=True)
    domain = (args.queries_path.split('/')[-1]).split('_')[0]

    print('save folder', folder)


    #print('redo in gen results', args.redo_gen)
    # for i, q in enumerate(queries_df["query"]):
    #     print('starting up', i)
    results = generate_results_by_qid( 
                            args.model_name, 
                            args.tool_selection,
                            qid = args.qid,
                            use_gt_doc = args.use_gt_doc, 
                            include_examples_in_gt_doc=args.include_examples_in_gt_doc,
                            use_tool_retrieval=args.use_tool_retrieval,
                            numberOfDems = args.numberOfDems, 
                            raw_dems = args.raw_dems, 
                            model_of_gen_doc = args.model_of_gen_doc, 
                            max_tokens_of_gen_doc = args.max_tokens_of_gen_doc, 
                            seed_of_gen_doc = args.seed_of_gen_doc,
                            includeParamsExplicitly_gen_doc = args.includeParamsExplicitly_gen_doc,
                            redo_gen = args.redo_gen,
                            traindems=traindems,
                            queries_df=queries_df,
                            initial_generate_with_online = args.initial_generate_with_online,
                            update=args.update,
                            use_val = args.use_val,
                            folder = folder,
                            domain_title = domain,
                            use_online_raw_dems = args.use_online_raw_dems,
                            onlinedems = onlinedems,
                            online_dems_from_raw_dems = args.online_dems_from_raw_dems,
                            attach_dems = args.attach_dems_to_gen_doc,
                            attach_lessons=args.attach_lessons,
                            reasoning_effort = args.reasoning_effort,
                            selected_dems = args.selected_dems
                        )
    
    # queries_df["answer"] = queries_df["answer"].apply(ast.literal_eval)

    # df = calculate_metrics(queries_df, results)
    
    #df.to_csv(os.path.join(folder,f'{domain}_results{f"_{domain}_tools_only" if args.tool_selection != "all" else ""}{"_trainq" if args.use_val else ""}.csv'))
