# Incremental pushes for a private team clone of the starter

Start on a clean branch in a private clone, with no staged changes. Verify origin points to your team. Copy only the project additions listed below from the extracted folder. Do not overwrite existing team work. Run each command separately. Stop if any command fails. Each push publishes the commits on this branch so far.

```powershell
git status --short
git remote -v
git switch -c feature/rescue-baseline
git add -- baseline/agent.py baseline/helpers.py baseline/best_weights/config.json baseline/best_weights/model.bin
git commit -m "Add trained dispatch and flight policy with V2 adapter"
git push -u origin feature/rescue-baseline

git add -- package.py
git commit -m "Package the four competition files"
git push

git add -- train.py export_policy.py
git commit -m "Train and export CEM policies"
git push

git add -- bench.py refine.py
git commit -m "Refine candidates on public training maps and benchmark policies"
git push

git add -- reports BASELINE.md GIT_STEPS.md
git commit -m "Document reproduction and public evaluation results"
git push
git status --short
```

The starter ignores ZIP files. Leave submission.zip out of Git and upload it separately to the private competition dataset. Open a pull request from the feature branch to your team branch after review.
