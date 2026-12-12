# How the draft reads

**Pangram supplied no score.** No manuscript text went to Pangram. I used the requested fallback to check whether a reader could follow the argument, see its limits and trace the numbers. These checks cannot determine authorship.

## Editorial checks applied

| Test | What changed or survived review |
|---|---|
| Can a reader describe the failure before encountering the algorithm? | The introduction opens on a real question. The draft originally said “We can trace this reversal to a simple pattern in that run.” The revision names the behavior directly. “When asked for a single answer, that trained model picked B, the second option, on every question.” The source record and the answer order are in [figure_data.json](figure_data.json). |
| Can a reader separate agreeing with oneself from ignoring the question? | Section 3 defines agreement within a question and top answer share across questions. Figure 2 plots both beside development accuracy. The discussion uses the constant-B example to show why the reward alone cannot separate the two behaviors. |
| Does a technical term earn its place? | The first draft used ARC in the abstract before defining it. The revision names the dataset there. Section 3 explains the comparison of a correct and an incorrect vote before introducing AUROC. It states what the training update does when every sample agrees. |
| Could someone misread the denominator? | Table 4 gives the joint rate and both conditional rates separately. Under Vote, 44.2% of questions had a unanimous error, 44.7% of unanimous votes were wrong and 98.5% of wrong votes were unanimous. See [error_rates.csv](../error_rates.csv). |
| Could a striking example stand in for a population estimate? | The wind question was chosen after reading the results. Figure 3 displays every eligible question under the same baseline criterion and marks the check exploratory. Table 4 retains the full follow-up denominator. |
| Do the verbs promise more than the design establishes? | The paper reports what each policy answered. It leaves open whether the gold reward repaired formatting or reasoning. It also reports the original prediction that failed, the limited controls, the dependence on answer extraction and the absence of training at the other model sizes. |

## Mechanical pass

[The script](audit_prose.py) reads the abstract, body and captions in [paper.tex](paper.tex), excluding headings, display equations, table cells, statements and bibliography. It treats lines as sentence units, splits caption sentences and counts inline math as one token. It also counts the two short fragments that introduce displayed equations. The word counts are editorial heuristics.

The final run counted 250 units, a median of 12.5 words and a maximum of 27. None exceeded the review threshold of 27 words. The longest sentence keeps the two error rates together for comparison. All four tracked abbreviations were expanded at first use. None of the phrases in the script's fixed watchlist remained. These results are recorded in [prose_checks.json](prose_checks.json). The threshold and watchlist are editing choices, with no validated relationship to an AI detector.

[The evidence and layout checks](check_paper.py) also passed. The [source guide](SOURCES.md) lists the project files behind each result. The reproducibility and AI use statements describe the limits of the rerun and the assistance used to prepare the paper.
