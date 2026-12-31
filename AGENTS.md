# ChessFly coding standards

- Study existing code first; follow its naming conventions, architecture and scientific notation (W, G, D, J, tau, tid, log-gains l_k).
- Write straightforward, idiomatic Python with meaningful domain-specific names. Avoid unnecessary classes, wrappers, helpers and premature abstractions.
- Keep functions focused with explicit inputs and outputs. Make mathematics traceable from equation to code; cite the equation in a one-line comment where helpful.
- Comment only to explain scientific reasoning, assumptions or implementation choices, not the next line.
- Keep documentation concise and ChessFly-specific; explain how to reproduce results.
- Avoid duplication, excessive defensive code, new dependencies and over-engineered configuration.
- Preserve existing numerical behaviour, random seeds, datasets and evaluation criteria. Never change them silently.
- Keep confirmatory and exploratory work separate. Never select gains using evaluation data; never fabricate or selectively omit results.
- Add targeted tests for eigenvalue derivations, finite differences and candidate evaluation as applicable. Report failed checks as clearly as passed ones.
- Preserve accurate AI-use disclosure and provenance (who/what wrote each new file, in the commit message and experiment README).

These standards were specified by MD Ali Ashraf Yad and recorded by ChatGPT.
