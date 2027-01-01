# Unsettled: a discovery engine for why shared expenses stay open

## Run the labelling on your PC (key stays in an environment variable)
Windows:  `set GEMINI_API_KEY=your_key`   Mac/Linux: `export GEMINI_API_KEY=your_key`

1. Golden set (30 reviews): `python scripts/run_labelling.py --golden --tag v3`
   Older prompt for the evidence log: `python scripts/run_labelling.py --golden --prompt scripts/prompt_v1.txt --tag v1`
2. About 1,000 reviews: `python scripts/run_labelling.py --reviews splitwise_reviews_india.csv splitwise_reviews_more.csv --extra data/extra_sources.json`
   Safe to stop and run again; finished reviews are skipped.
3. Test without AI (numbers are fake): add `--mock`.

## Deploy
Netlify: set env var `GEMINI_API_KEY` (never in files). Deploy this folder. Run `python scripts/make_shared.py` after changing codebook or prompt.
Tests: `python scripts/validate.py` and `node netlify/functions/test_label.js`.
