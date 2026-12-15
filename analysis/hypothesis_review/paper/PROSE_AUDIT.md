# How the draft reads

**Pangram supplied no score.** No manuscript text went to Pangram. I used the requested fallback to check whether a reader could follow the argument, see its limits and trace the numbers. These checks cannot determine authorship.

## Editorial checks applied

| Test | What changed or survived review |
|---|---|
| Does the opening case represent every run? | Three vote-trained runs switched to hail on every sample. Two still chose wind on every sample. The opening describes both outcomes. We selected the case after seeing the results. [Sampled answers](figure_data.json) and [checks](check_paper.py) document the comparison. |
| Can a reader distinguish repeated samples from repeated answers across questions? | Section 3 defines agreement within a question and top answer share across questions. Figure 2 plots both beside development accuracy. The introduction uses the constant-B example to show why the reward alone cannot separate the two behaviors. |
| Does a technical term earn its place? | The first draft used ARC in the abstract before defining it. The revision names the dataset there. Section 3 explains the comparison of a correct and an incorrect vote before introducing AUROC. It states what the training update does when every sample agrees. |
| Could someone misread the denominator? | Table 4 gives the joint rate and both conditional rates separately. Under Vote, 44.2% of questions had a unanimous error, 44.7% of unanimous votes were wrong and 98.5% of wrong votes were unanimous. See [error_rates.csv](../results/error_rates.csv). |
| Could a striking example stand in for a population estimate? | The wind question was chosen after reading the results. Figure 3 displays every eligible question under the same baseline criterion and marks the check exploratory. Table 4 retains the full follow-up denominator. |
| Do the verbs promise more than the design establishes? | The paper reports what each policy answered. It leaves open whether the gold reward repaired formatting or reasoning. It also reports the original prediction that failed, the limited controls, the dependence on answer extraction and the absence of training at the other model sizes. |

## Scope after revision

The abstract asks whether agreement can guide learning without an answer key. It briefly describes a prior result on math problems, states the prediction about question format and describes the preliminary accuracy losses and constant answers. Two bracketed prompts reserve the closing lines for the ongoing experiments and their implications. The body reports the estimates and limits the unanimous-error analysis to one decoding seed. The discussion keeps the cause of repetition, any benefit from improved reasoning, and the training comparison across sizes open. The earlier prediction about what a human review process would miss was removed. The conditional fractions remain in Table 4 as measurements of the saved votes.

## Mechanical pass

[The script](audit_prose.py) reads the abstract, body and captions in [paper.tex](paper.tex), excluding headings, display equations, table cells, statements and bibliography. It treats lines as sentence units, splits caption sentences and counts inline math as one token. It also counts the two short fragments that introduce displayed equations. The word counts are editorial heuristics.

The latest run counted 250 units, a median of 12.5 words and a maximum of 27. None exceeded the review threshold of 27 words. The longest sentence explains why selecting questions using one baseline draw limits the interpretation of reversals. All four tracked abbreviations were expanded at first use. None of the phrases in the script's fixed watchlist remained. These results are recorded in [prose_checks.json](prose_checks.json). The threshold and watchlist are editing choices, with no validated relationship to an AI detector.

[The evidence and layout checks](check_paper.py) also passed. The [source guide](SOURCES.md) lists the project files behind each result. The reproducibility and AI use statements describe the limits of the rerun and the assistance used to prepare the paper.
