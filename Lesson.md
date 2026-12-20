# Lesson.md: how Sajid likes this project worked on

- Purpose: a recruiter-facing AI security portfolio piece. Every claim in the README must point to a committed, reproducible result file.
- Show the full loop the recruiter brief asks for: what broke (v0), how it was fixed (v1), how it was verified (re-run the same attacks, measure what still works).
- Keep numbers honest: say what the test does not prove, and never round a result up.
- Keep the existing language (standard-library Python) so CI, Windows and Kaggle all run it with no installs. Default for new projects is Rust/Tauri.
- Security first: no secrets in the repo or logs (canaries are fake), dangerous test files are generated at test time and never loaded or committed as binaries.
- Verification happens in three places: local tests, GitHub Actions, and the private Kaggle notebook sajidhossain004/ai-security-portfolio-verification.
- Any model trained for the project goes on his Hugging Face account and gets listed in the report.
- Explanations to him: simple, like explaining to a 12-year-old. Commands: full paths, copy-paste ready.
