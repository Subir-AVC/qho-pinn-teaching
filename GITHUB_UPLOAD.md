# GitHub Upload Steps

This folder is ready to be uploaded as a GitHub repository.

Recommended repository name:

```text
qho-pinn-teaching
```

Suggested upload workflow:

```bash
cd qho-pinn-teaching-github
git init
git add .
git commit -m "Initial QHO PINN teaching example"
git branch -M main
git remote add origin https://github.com/<username>/qho-pinn-teaching.git
git push -u origin main
```

After creating the GitHub repository, replace `<username>` in the following files with the actual GitHub user or organization name:

- `CITATION.cff`
- the GitHub reference in `qho_pinn_teaching_article_iop.tex`

Then recompile the manuscript once more.
