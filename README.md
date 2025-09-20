# api_demonstrations
Learning API functionality from demonstration - Internship Project by Bhrij

This project supports WorkBench, Tau-Bench, and CRMArena

To run:

First export the project folder path:
`export PYTHONPATH=path_to_project_folder/api_demonstrations`

Install requirements:
`pip install -r requirements.txt`

To run a dataset:

`./scripts/run.sh --dataset [ARG 1] --seeds [ARG 2] --model_agent [ARG 3] --model_of_gen_doc [ARG 4]`

ARG 1 is the dataset name (workbench, taubench, crmarena)

ARG 2 is the list of trial seeds to run in parallel default is (2003, 2004, 2005)

ARG 3 is the model of the API-based agent

ARG 4 is the model of the document genertor, evaluator, and guideline generator


