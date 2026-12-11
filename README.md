# CICS Hub AI: On-Device Text Intelligence for Campus Announcements

| Project detail | Information |
|---|---|
| Group | [PLACEHOLDER: group name] |
| Members and roles | [PLACEHOLDER: member names and roles] |
| Course | [PLACEHOLDER: course code and course title] |
| Professor | [PLACEHOLDER: professor name] |
| School year | [PLACEHOLDER: school year] |

## Table of Contents

1. [Overview](#overview)
2. [Background](#background)
3. [Algorithms](#algorithms)
   - [Text preprocessing](#51-text-preprocessing)
   - [TF-IDF](#52-tf-idf)
   - [Multinomial Logistic Regression](#53-multinomial-logistic-regression)
   - [Multinomial Naive Bayes](#54-multinomial-naive-bayes)
   - [Cosine similarity](#55-cosine-similarity)
   - [Worked example](#56-worked-example)
   - [Algorithm choices](#57-why-these-algorithms)
4. [Dataset](#dataset)
5. [Methodology](#methodology)
6. [Results](#results)
7. [Integration with CICS Hub](#integration-with-cics-hub)
8. [Repository structure](#repository-structure)
9. [Installation and reproduction](#installation-and-reproduction)
10. [Running the app with AI features](#running-the-app-with-ai-features)
11. [Testing](#testing)
12. [Limitations and future work](#limitations-and-future-work)
13. [References](#references)
14. [Acknowledgements](#acknowledgements)

## Overview

CICS Hub AI adds three text features to the campus announcements app: on-device
category suggestions, similarity-based feed search, and an optional duplicate
warning before publishing. The classifier is trained in Python and exported
as a compact JSON model that Dart evaluates locally. Search and duplicate
detection share a separate sparse TF-IDF and cosine-similarity engine built
from posts loaded in the app. All training and evaluation data in this
repository is synthetic; the reported results are prototype results, not
evidence of performance on real campus announcements.

| Feature | Algorithm | Where it appears | Problem addressed |
|---|---|---|---|
| Category Suggestion | Word-unigram TF-IDF + multinomial Logistic Regression | Create Post category selection | Helps officers choose among Events, Merch, Membership Fee, and Educational. |
| Smart Search | Runtime word + character 3-gram TF-IDF with cosine similarity | Discover/feed search | Finds relevant posts when a query has a typo or uses only part of a word. |
| Duplicate Detection | The same runtime TF-IDF and cosine engine | Before a post is published | Warns an officer when a non-archived post from the same organization is similar. |

## Background

CICS Hub is a student-organization portal for announcements, organization
information, and student task tracking. The original portal repository is
[yeloooooooooooooo/dept-org-portal](https://github.com/yeloooooooooooooo/dept-org-portal).
Its README credits the 3rd-year CICS developers Gian Louie Baes (HaiseSasaki23),
Carl John Cueto (Cjaizee), Nicko Bryan Davalos (bercadets), and Jmar Oliver
(yeloooooooooooooo).

The project problem is practical: officers must assign a category while
writing, students need to find posts using imperfect queries, and officers
can accidentally publish a near-copy. Keyword rules can be brittle when the
same idea is phrased differently. Small, local text models fit this problem
because the category set is fixed and similarity can be computed directly over
the announcements already loaded by the app. This implementation deliberately
uses lightweight lexical models instead of depending on a hosted inference
service.

## Algorithms

### 5.1 Text preprocessing

Python's `src/preprocess.py` and Dart's category classifier use the same
normalization sequence:

1. Convert the input to lowercase.
2. Replace URLs matching `https?://\S+|www\.\S+` with a space.
3. Replace characters not matching ASCII `a-z`, digits `0-9`, or whitespace
   (`[^a-z0-9\s]`) with spaces.
4. Collapse consecutive whitespace and trim leading/trailing whitespace.
5. Split on spaces and discard tokens shorter than two characters.

There is no stemming or stop-word removal. This contract must remain identical
in Python and Dart: the exported vocabulary and weights are indexed using the
Python tokens, while the app must produce the same tokens to look up those
weights. The golden-prediction parity test detects drift in this contract.

The classifier uses word unigram features. The similarity engine reuses the
same normalization, then adds a separate family of character features.

### 5.2 TF-IDF

For a term or feature \(t\) in document \(d\), term frequency is its raw count:

\[
\operatorname{tf}(t,d)=\operatorname{count}(t,d)
\]

With \(N\) documents and document frequency \(\operatorname{df}(t)\), scikit-learn
uses smoothed inverse document frequency:

\[
\operatorname{idf}(t)=\log\left(\frac{1+N}{1+\operatorname{df}(t)}\right)+1
\]

The unnormalized feature weight is:

\[
\operatorname{tfidf}(t,d)=\operatorname{tf}(t,d)\operatorname{idf}(t)
\]

For a vector \(x\), L2 normalization divides each component by the Euclidean
norm:

\[
\hat{x}=\frac{x}{\lVert x\rVert_2},\qquad
\lVert x\rVert_2=\sqrt{\sum_i x_i^2}
\]

`src/train.py` uses scikit-learn's `TfidfVectorizer` with the shared tokenizer,
raw term frequency, smoothed IDF, and L2 normalization. The exported category
model contains the vocabulary, IDF values, coefficients, and intercepts.
Similarity features are assembled at runtime in Dart; their document
frequencies come from the currently indexed posts, not from the classifier's
training data.

### 5.3 Multinomial Logistic Regression

The classifier predicts one of four categories. For class \(k\), its linear
score is:

\[
z_k = w_k^\mathsf{T}x+b_k
\]

The multinomial softmax turns the class scores into probabilities:

\[
P(y=k\mid x)=\frac{\exp(z_k)}{\sum_j \exp(z_j)}
\]

During training, scikit-learn's `LogisticRegression` learns the class weight
vectors and intercepts by minimizing regularized classification loss over the
labeled TF-IDF examples. The configured solver is `lbfgs`, with
`max_iter=1000` and `random_state=42`. The Dart client computes the linear
scores and softmax from the exported JSON; it does not need a Python runtime.

The app only displays a suggestion when its largest class probability is at
least **60%**. This is a UI cutoff, not a guarantee that a prediction is
correct.

### 5.4 Multinomial Naive Bayes

`MultinomialNB` is trained on the same TF-IDF features as a comparison model.
It estimates class and feature probabilities with additive smoothing, then
selects the most probable class. It is a compact, common text-classification
baseline; in this experiment its holdout and cross-validation results match
Logistic Regression on the synthetic dataset.

### 5.5 Cosine similarity

Smart Search and Duplicate Detection use the same runtime sparse-vector
engine. It combines prefixed word features (`w:`) with prefixed character
features (`c:`), so the two feature types cannot collide. Each word is padded
with a leading and trailing space before generating character 3-grams. For
example:

```text
" shirt " -> " sh", "shi", "hir", "irt", "rt "
```

Character 3-grams allow partial words and many small spelling errors to share
features. For example, `tshirt` and `shirt` share internal trigrams even though
they are not equal as whole-word tokens. They do not provide semantic
understanding; unrelated synonyms still need shared lexical features.

Both query and document vectors are TF-IDF weighted and L2-normalized. Cosine
similarity is:

\[
\cos(A,B)=\frac{A\cdot B}{\lVert A\rVert_2\lVert B\rVert_2}
\]

Because the vectors are normalized, the implementation computes the sparse
dot product \(A\cdot B\). Feed substring matches remain first; other feed
results need a score of at least `0.15`. Duplicate Detection currently uses
the single shared `DUPLICATE_THRESHOLD` constant, set to `0.50`.

### 5.6 Worked example

`src/worked_example.py` loads the actual exported
`model/category_model.json`, reads synthetic post `seed-001`, applies the Dart
model's token/vector/scoring steps, and saves the values in
`results/worked_example.json`. The display strings below are copied from that
generated output, at its 12-decimal precision.

Sample title: **CICS Tech Summit registration is open** (`seed-001`).

Top TF-IDF terms:

| Term | TF-IDF weight |
|---|---:|
| open | 0.307488495163 |
| summit | 0.218220049278 |
| innovators | 0.218220049278 |
| industry | 0.218220049278 |
| guests | 0.218220049278 |
| talks | 0.218220049278 |
| demos | 0.218220049278 |
| networking | 0.218220049278 |

Class scores and resulting softmax probabilities:

| Class | Linear score | Softmax probability |
|---|---:|---:|
| Educational | -0.411370130139 | 0.124407826463 |
| Events | 1.196884846339 | 0.621303734908 |
| Membership Fee | -0.472092660454 | 0.117078255507 |
| Merch | -0.313421288608 | 0.137210183122 |

**Prediction: Events.** Its probability clears the app's 60% suggestion
cutoff. Reproduce the values with `py src/worked_example.py` or, inside the
activated virtual environment, `python src/worked_example.py`.

### 5.7 Why these algorithms

The selected methods are lightweight and can run against local data. The
following is a qualitative design comparison, not a benchmark measured by this
project:

| Approach | Accuracy potential | Model size | Offline support | Explainability | Integration effort |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression (selected classifier) | Good for stable, labeled categories; depends on representative data | Small vocabulary and weight arrays | Yes, after asset is installed | Moderate; inspect terms and class weights | Moderate |
| TF-IDF + cosine (selected search and duplicate method) | Good for lexical overlap; weak on meaning-only matches | Small sparse index over loaded posts | Yes, over loaded posts | High; shared terms and scores are inspectable | Moderate |
| BERT or sentence embeddings | Higher semantic potential when appropriate data and model are available | Usually larger | Possible with a suitable local model, with device cost | Lower than sparse term matching | High |
| Server-side model API | Depends on the hosted model and task | Small client; model hosted remotely | No network-independent inference | Depends on provider | High; network, security, and service integration |
| Rule-based keywords | Limited to phrases anticipated in advance | Very small | Yes | High | Low initially, growing maintenance cost |

## Dataset

`data/seed_posts.csv` has this schema:

| Column | Meaning |
|---|---|
| `id` | Stable synthetic post identifier |
| `org` | Organization code |
| `title` | Announcement title |
| `description` | Announcement text |
| `category` | One of the four classifier labels |
| `source` | Data provenance marker |

The category distribution, computed from the CSV, is:

| Category | Posts |
|---|---:|
| Events | 40 |
| Merch | 40 |
| Membership Fee | 40 |
| Educational | 40 |
| **Total** | **160** |

Every seed row is marked `source=synthetic`. The examples are generated
placeholder announcements used to build and exercise the pipeline without
claiming access to real student communications. The search evaluation set is
`data/search_queries.csv` (34 queries with expected relevant post IDs). The
duplicate evaluation set is `data/duplicate_pairs.csv` (40 pairs: 20 reworded
duplicates and 20 unrelated posts).

The next data step is for the project team to work with the Data Science team
([PLACEHOLDER: Data Science teammate names]) to obtain permission, label real
announcements, and create organization/time-separated evaluation sets. Real
posts must not be added without authorization.

## Methodology

`src/train.py` joins each title and description with one space, then uses a
stratified 80/20 train/test split with `random_state=42`. The resulting
partition sizes are in `results/metrics.json`. It evaluates both models on
the same holdout set. It also runs stratified 5-fold cross-validation on the
training partition with shuffling and `random_state=42`.

The reported metrics mean:

- **Accuracy:** fraction of predictions that match their labels.
- **Precision:** fraction of predicted positives that are relevant/correct;
  classifier precision is macro-averaged across categories.
- **Recall:** fraction of relevant/correct items recovered; classifier recall
  is macro-averaged across categories.
- **F1:** harmonic mean of precision and recall; classifier F1 is
  macro-averaged across categories.
- **Precision@5:** fraction of the first five search results marked relevant,
  averaged over queries.
- **MRR:** mean reciprocal rank of the first relevant search result.

`src/eval_similarity.py` compares substring search with cosine-ranked
similarity results using a `0.15` score cutoff. It also measures duplicate
precision, recall, and F1 at thresholds from `0.50` to `0.90` in `0.05`
increments. Its separate false-positive analysis compares every pair of
distinct seed posts within the same organization.

## Results

All reported results are from the files under `results/`; the classifier
values below reproduce `results/results.md` and `results/metrics.json`, while
similarity values reproduce `results/similarity_evaluation.md` and
`results/similarity_metrics.json`.

### Classifier

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | 5-fold CV accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 |
| Multinomial Naive Bayes | 1.000 | 1.000 | 1.000 | 1.000 | 0.992 |

For both models, the exact cross-validation means in `metrics.json` are
accuracy `0.992`, macro precision `0.9928571428571429`, macro recall
`0.9916666666666668`, and macro F1 `0.9916083916083916`. The 5-fold accuracy
values are `[1.0, 1.0, 1.0, 0.96, 1.0]` for each model.

![Logistic Regression confusion matrix](results/confusion_logistic_regression.png)

![Multinomial Naive Bayes confusion matrix](results/confusion_naive_bayes.png)

Each model achieved the displayed perfect holdout metrics on this dataset.
That result reflects the synthetic examples' repeated, clean patterns and
must not be interpreted as expected accuracy on real posts.

### Smart Search

| Method | Precision@5 | MRR |
|---|---:|---:|
| Substring | 0.241 | 0.294 |
| TF-IDF | 0.788 | 0.971 |

On these synthetic queries, similarity ranking improves both retrieval
measures. The benchmark is small and the expected IDs are hand-labeled; the
result does not establish real-world search quality.

### Duplicate Detection

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.50 | 1.000 | 0.600 | 0.750 |
| 0.55 | 1.000 | 0.300 | 0.462 |
| 0.60 | 1.000 | 0.100 | 0.182 |
| 0.65 | 1.000 | 0.050 | 0.095 |
| 0.70 | 0.000 | 0.000 | 0.000 |
| 0.75 | 0.000 | 0.000 | 0.000 |
| 0.80 | 0.000 | 0.000 | 0.000 |
| 0.85 | 0.000 | 0.000 | 0.000 |
| 0.90 | 0.000 | 0.000 | 0.000 |

![Duplicate-detection threshold precision, recall, and F1](results/duplicate_thresholds.png)

The selected threshold is **0.50** because it has the highest F1 in the
40-labeled-pair synthetic evaluation: precision `1.000`, recall `0.600`, and
F1 `0.750`. At `0.55`, F1 is `0.462`; at `0.60`, it is `0.182`. The
same-organization risk analysis treats all 3,120 distinct-post pairs as
non-duplicates: **0 pairs** reached `0.50`, `0.55`, or `0.60` (**0.00%** at
each threshold). The five closest negatives scored `0.437`, `0.433`, `0.428`,
`0.421`, and `0.418`. These false-positive results support `0.50` on this
synthetic corpus, but the threshold still needs re-tuning on authorized real
posts.

`results/similarity_evaluation.md` contains the exact five pairs and titles;
`results/similarity_metrics.json` contains their full-precision values.

## Integration with CICS Hub

### Architecture

```mermaid
flowchart LR
    A["Synthetic labeled CSV"] --> B["src/train.py"]
    B --> C["Vectorizer and Logistic Regression joblib artifacts"]
    C --> D["src/export.py"]
    D --> E["model/category_model.json"]
    E --> F["Copy JSON into Flutter assets/models"]
    F --> G["CategoryClassifier loads exported JSON"]
    G --> H["CreatePostScreen category suggestion"]
    I["Currently loaded feed posts"] --> J["SimilarityIndex builds runtime sparse vectors"]
    J --> K["Discover smart search"]
    J --> L["CreatePostScreen duplicate check"]
    M["src/eval_similarity.py"] --> N["Search, threshold, and same-org risk reports"]
```

### Category suggestion while typing

```mermaid
sequenceDiagram
    actor Officer
    participant Screen as CreatePostScreen
    participant Classifier as CategoryClassifier
    participant Asset as Exported JSON asset
    Officer->>Screen: Edit title or description
    Screen->>Screen: Wait for 500 ms debounce
    Screen->>Classifier: Predict normalized text
    Classifier->>Asset: Load model once if needed
    Asset-->>Classifier: Labels, vocabulary, IDF, coefficients
    Classifier-->>Screen: Label and softmax probabilities
    alt Confidence is at least 60 percent
        Screen-->>Officer: Show AI suggested label
        opt New post and no manual category choice
            Screen->>Screen: Select suggested category
        end
    else Confidence is below 60 percent
        Screen-->>Officer: No suggestion is applied
    end
```

### Smart search

```mermaid
flowchart TD
    A["Feed posts arrive from existing stream"] --> B["Build or rebuild runtime index when list changes"]
    C["User enters query"] --> D["Normalize and vectorize query"]
    B --> E["Sparse cosine scores"]
    D --> E
    E --> F["Keep substring matches first"]
    F --> G["Append other posts with score at least 0.15"]
    G --> H["Apply existing organization and category filters"]
    H --> I["Show ranked feed results"]
```

### Duplicate check before publishing

```mermaid
flowchart TD
    A["Officer submits published post"] --> B["Use existing posts stream"]
    B --> C["Keep same-organization non-archived posts"]
    C --> D["Build shared TF-IDF index; exclude edited post ID"]
    A --> E["Vectorize draft title and description"]
    D --> F["Find top cosine match"]
    E --> F
    F --> G{"Score at least 0.50?"}
    G -->|No| H["Publish normally"]
    G -->|Yes| I["Show title, date, and similarity"]
    I --> J{"Officer choice"}
    J -->|Review| K["Cancel publish and return to draft"]
    J -->|Publish anyway| H
    B -. "Fetch or comparison fails" .-> H
```

### App files

| App path | Change | Purpose |
|---|---|---|
| `AI_FEATURES.md` | Added | Short fork-side feature and test pointer. |
| `pubspec.yaml` | Modified | Registers the classifier model asset directory. |
| `assets/models/category_model.json` | Added | Exported category classifier used by Flutter. |
| `lib/services/category_classifier.dart` | Added | Loads the model, normalizes text, and computes class probabilities. |
| `lib/services/text_similarity.dart` | Added | Shared sparse TF-IDF/cosine engine and `DUPLICATE_THRESHOLD`. |
| `lib/main.dart` | Modified | Runtime feed index, ranked search, and debug-only search logs. |
| `lib/screens/create_post_screen.dart` | Modified | Debounced category suggestion, duplicate warning, and debug-only duplicate log. |
| `test/golden_predictions.json` | Added | Expected category predictions generated by Python export. |
| `test/category_classifier_test.dart` | Added | Python/Dart prediction parity tests. |
| `test/text_similarity_test.dart` | Added | Search, ordering, duplicate-threshold, and edit-exclusion tests. |

### UX and runtime rules

- Category inference waits **500 ms** after title/description edits.
- Suggestions are shown only when the model's top probability is at least
  **60%**.
- A manual category choice is respected. In edit mode, a suggestion is a hint
  and does not automatically change the saved category.
- Duplicate warnings provide **Review** (cancel publishing) and
  **Publish anyway** (continue). The check excludes the post being edited.
- Duplicate-check errors fail open: the check is skipped and publishing
  proceeds normally.
- No Supabase tables, queries, or backend code were changed; the duplicate
  check uses the repository's existing post stream. Feature computations run
  on-device. Search works locally over posts already loaded; fetching current
  posts and publishing still use the app's existing Supabase connectivity.

### Screenshots

The supplied create-post capture shows both the selected Merch category and
its AI suggestion. The other captures show smart-search results and the
duplicate warning.

| Screenshot | Capture |
|---|---|
| Category suggestion UI | ![Category suggestion screenshot](docs/screenshots/category-suggestion.png) |
| AI suggested label | ![AI suggested label screenshot](docs/screenshots/category-suggestion.png) |
| Smart search after | ![Smart search after screenshot](docs/screenshots/smart-search-after.png) |
| Duplicate warning dialog | ![Duplicate warning screenshot](docs/screenshots/duplicate-warning-dialog.png) |

The `integration/` directory holds snapshot copies of the four Dart service
and test files plus focused excerpts from the fork diffs. The fork branch
remains the source of truth; see [integration/README.md](integration/README.md).

## Repository structure

```text
cics-hub-ai/
|-- .gitignore                         Ignore virtualenv and Python cache files
|-- README.md                          Project documentation and results
|-- requirements.txt                   Pinned Python dependencies
|-- data/
|   |-- seed_posts.csv                 Synthetic classifier corpus
|   |-- search_queries.csv             Synthetic query/relevance labels
|   `-- duplicate_pairs.csv            Synthetic duplicate/non-duplicate labels
|-- docs/
|   `--screenshots/                   Supplied app screenshots
|-- integration/
|   |-- README.md                      Snapshot/source-of-truth note
|   |-- category_classifier.dart       Copied Flutter classifier
|   |-- text_similarity.dart           Copied Flutter similarity engine
|   |-- category_classifier_test.dart  Copied classifier parity test
|   |-- text_similarity_test.dart      Copied similarity tests
|   |-- create_post_screen_changes.md  Duplicate-flow diff excerpts
|   `-- main_search_changes.md         Feed-search diff excerpts
|-- model/
|   |-- category_model.json            Dart-compatible exported model
|   |-- vectorizer.joblib              Fitted Python vectorizer
|   `-- logistic_regression.joblib     Fitted category classifier
|-- results/
|   |-- metrics.json                   Machine-readable classifier metrics
|   |-- results.md                     Classifier report
|   |-- confusion_logistic_regression.png
|   |-- confusion_naive_bayes.png
|   |-- similarity_metrics.json        Machine-readable search/duplicate results
|   |-- similarity_evaluation.md       Similarity metrics and false-positive audit
|   |-- duplicate_thresholds.png       Threshold precision/recall/F1 plot
|   `-- worked_example.json            Exported-model example output
|-- src/
|   |-- preprocess.py                  Shared Python normalization
|   |-- train.py                       Train and compare classifiers
|   |-- export.py                      Export JSON weights and golden predictions
|   |-- eval_similarity.py             Evaluate search and duplicate detection
|   `-- worked_example.py              Trace one post through exported JSON
`-- tests/
    `-- golden_predictions.json        Python-generated parity cases
```

## Installation and reproduction

The pinned requirements were installed and the scripts were run with Python
3.15.0 on Windows. From the `cics-hub-ai` project root, PowerShell setup and
reproduction commands are:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\train.py
python src\export.py
python src\eval_similarity.py
python src\worked_example.py
deactivate
```

On Windows, the `py` launcher can also run the scripts after the required
packages are installed:

```powershell
py src\train.py
py src\export.py
py src\eval_similarity.py
py src\worked_example.py
```

The same script commands using `python` were verified inside the activated
virtual environment; the `py` commands were also run successfully.

The scripts write classifier metrics and confusion matrices under `results/`,
fitted artifacts under `model/`, the Dart JSON model and parity cases during
export, similarity metrics and a plot during evaluation, and the worked
example output under `results/`.

### Updating the model in the app

After changing labels or training data:

1. Run `train.py` to fit a new vectorizer and classifiers.
2. Run `export.py` to write the Dart model and Python-generated golden cases.
3. From the `cics-hub-ai` root, copy both generated artifacts into the sibling
   app checkout:

   ```powershell
   Copy-Item model\category_model.json ..\dept-org-portal\assets\models\category_model.json -Force
   Copy-Item tests\golden_predictions.json ..\dept-org-portal\test\golden_predictions.json -Force
   ```

4. From the app root, run:

   ```powershell
   flutter test test\category_classifier_test.dart test\text_similarity_test.dart
   ```

This copy process was checked against the current app checkout; its exported
model and golden file already match the copies in the app.

## Running the app with AI features

The published fork URL is
[https://github.com/Ken-zaki/dept-org-portal](https://github.com/Ken-zaki/dept-org-portal).
To clone its currently published default branch:

```powershell
git clone --branch main https://github.com/Ken-zaki/dept-org-portal.git dept-org-portal
cd dept-org-portal
```

The feature branch `feature/ai-category-suggestion` is present in the supplied
local checkout but is not advertised by the fork's remote at the time of this
documentation. No push was made. In the existing checkout that contains the
branch, select it with:

```powershell
git switch feature/ai-category-suggestion
```

A fresh clone of the published default branch cannot check out that
local-only branch until it is made available at
**[PLACEHOLDER: fork URL containing feature branch]**. From the AI-enabled app
checkout, fetch packages, run the app on a connected device, and run the
focused tests:

```powershell
flutter pub get
flutter run -d windows
flutter test test\category_classifier_test.dart test\text_similarity_test.dart
```

`flutter run -d windows` is the Windows desktop launch command; choose another
device ID from `flutter devices` when using a different target.

## Testing

The focused suite verifies:

- Category classifier normalization and parity with all Python-generated
  golden predictions. The Dart test compares every class probability with the
  Python value using the existing `1e-4` tolerance.
- Similarity behavior: `tshirt` finds the shirt post, membership queries rank
  membership posts ahead of unrelated content, the reworded example crosses
  `DUPLICATE_THRESHOLD`, an unrelated same-organization example stays below
  it, editing excludes the post itself, and an empty query preserves order.

Run both AI test files from the app root:

```powershell
flutter test test\category_classifier_test.dart test\text_similarity_test.dart
```

Manual UI checklist:

| Check | Expected behavior | Screenshot |
|---|---|---|
| Type a category-specific title/description | Suggestion appears after the debounce when confidence reaches the cutoff | [Category suggestion](docs/screenshots/category-suggestion.png) |
| Observe the suggested label | Label and confidence are visible; a manual chip choice remains selected | [AI suggested label](docs/screenshots/category-suggestion.png) |
| Search a typo such as `tshirt` | Matching shirt post is discoverable, with substring results kept first | [Search result](docs/screenshots/smart-search-after.png) |
| Submit a similar same-org draft | Warning shows title/date/score; Review cancels and Publish anyway proceeds | [Duplicate warning](docs/screenshots/duplicate-warning-dialog.png) |
| Run the focused tests | Category goldens and similarity cases pass | Verified with the Flutter test command above. |

The older `test/widget_test.dart` is a pre-existing app-shell test that needs
Supabase initialization. It fails in the isolated widget-test environment
before these AI feature tests run; this project did not change that test or
the repository's Supabase initialization. The focused AI test command above
does not depend on the widget test.

## Limitations and future work

- **Synthetic training and evaluation data:** the reported classifier and
  retrieval metrics are not estimates of real deployment performance.
- **Keyword-based similarity:** this is not semantic understanding. A query
  containing `bayad` will not match a post that only says `fee` by meaning.
- **Taglish and spelling variation:** character 3-grams help with some partial
  words and typos, but the ASCII normalization and lexical features do not
  translate or understand all Taglish phrasing.
- **Threshold calibration:** `0.50` was selected from synthetic duplicate
  pairs and the same-org false-positive audit. Re-tune it on representative,
  permissioned real posts before production use.
- **Live data and connectivity:** similarity calculations are local, but
  refreshing posts and publishing still use the existing Supabase connection.
- **Widget shell test:** `test/widget_test.dart` has a pre-existing
  Supabase-initialization failure in the isolated test environment; it was
  not introduced or fixed by this work.

Future work includes collecting authorized and labeled announcements with
the Data Science team, evaluating by organization and time period, testing
sentence embeddings for meaning-based retrieval, and extracting dates or
deadlines as structured reminders.

## References

Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to
information retrieval*. Cambridge University Press. Chapter 6, “Scoring, term
weighting and the vector space model.” http://www-nlp.stanford.edu/IR-book/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel,
O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J.,
Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011).
Scikit-learn: Machine learning in Python. *Journal of Machine Learning
Research, 12*, 2825–2830. https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html

Scikit-learn developers. (n.d.). *TfidfVectorizer*.
https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

Scikit-learn developers. (n.d.). *LogisticRegression*.
https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

Scikit-learn developers. (n.d.). *MultinomialNB*.
https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html

Flutter team. (n.d.). *Flutter documentation*. https://docs.flutter.dev/

Dart team. (n.d.). *Dart documentation*. https://dart.dev/

CICS Hub developers. (n.d.). *dept-org-portal* [Source code].
https://github.com/yeloooooooooooooo/dept-org-portal

## Acknowledgements

We acknowledge the 3rd-year CICS Hub developers credited in the original
repository for building the campus portal this work integrates with. We also
thank our Data Science teammates ([PLACEHOLDER: Data Science teammate names])
for their planned collaboration on collecting, labeling, and evaluating
authorized real announcements.
