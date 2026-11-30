# Archived notebook

`original_data_generation.ipynb` is the original all-in-one notebook this project started from. It is kept for reference only:

- **It is not run** by the pipeline, the API or the tests, and editing it changes nothing.
- **It does not match current behaviour.** Several issues in it were fixed in `src/` (see [`MIGRATION_NOTES.md`](../../MIGRATION_NOTES.md)):
  - cash and international flags ignored the transaction type;
  - the structuring scenario found cases for only 4 of 100 customers;
  - generated data ended on the day of the run, so results changed daily;
  - the decision threshold came from one small validation split, with recall ties going to the least precise threshold;
  - there were no benign look-alike customers.
- Its outputs were written to the notebook's working directory, not to `data/` and `outputs/`.

All current logic lives in `src/`. Use `python run_pipeline.py` to generate data and train the models, `python -m uvicorn main:app` to serve the API, and `../aml_project_walkthrough.ipynb` to explore the pipeline step by step.
