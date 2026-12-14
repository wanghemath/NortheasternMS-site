# Northeastern MS program review
Project 2 · 2026–2027 catalog · 13 December 2026

Extract the ZIP, then open **index.html** in a modern browser. All measures, course descriptions, filters and CSV exports work offline. Source links need an internet connection. The external catalog can change after this snapshot.

Course comparisons include only numbers strictly above 5000. Published degree totals remain unchanged. Prerequisite text can reference courses outside this scope.

## Start with the decision

Use **MS program findings.docx** for a three-page discussion. Start with Finance and Quantitative Finance, then the three pharmaceutical science degrees. In both cases compare coordinated delivery with a single degree offering concentrations. Engineering and social science methods offer opportunities to improve coordination while keeping separate degrees. A voluntary MATH 7342 and MATH 7343 route is available in Applied Mathematics, Mathematics and one Statistics concentration.

The evidence supports faculty review. The catalog does not show which students enroll, how often courses run, whether teaching is already shared, financial effects, demand by location or the effect of eliminating a degree. The review found no immediate full merger case under its stated criteria.

## What to open

- **Review cases** contains twelve faculty discussions. Choose a recommendation to see the courses, limitations and next action. Open a comparison for details. The recommendations are judgments based on the catalog.
- **Compare pairs** lets you choose two degrees or one degree and all 93 peers. Use the two page selectors within a comparison to check campuses and routes. The first combination is just the first page in each family.
- **All programs** shows each degree, its strongest peers, the explicit fixed block and the course lists. Expand campus pages to check the input text, alternatives and source links.
- **Applied Math** shows how the same eight hours would count in three different programs.
- **Methods & scope** explains the assumptions, how many cases pass each test and how to interpret missing data.

## Data files

All CSV files use UTF-8 with a byte-order mark. Columns containing lists generally use a vertical bar. School labels reflect catalog groupings. Hours are semester hours. A blank numeric score has insufficient input. The value zero is an observed result under the stated rules.

| File | Contents |
| --- | --- |
| review-worksheet.csv | Twelve discussions with blank columns for owner, requested evidence, decision and date. Save a working copy. |
| screened-pairs.csv | Fourteen pairs meeting at least one of three review rules. Several pairs can belong to one case. |
| pairs.csv | All 4,371 comparisons, including directional coverage, common courses, common skills, the highest distinct fixed course match, review flags and merger test. |
| programs.csv | All 94 degrees. Strongest peers are drawn from all 93 alternatives, including flagged programs. Ties use introduction similarity. |
| routes.csv | All 224 catalog pages, their zero-based page IDs, status, campus, fixed codes and hours, interpretation notes, credit caveats, source URL and SHA-256. |
| case-routes.csv | All 173 cross-program page combinations for the case groups. Check campus, entry route and location before comparing. |
| course-roles.csv | The 8,982 page–course links above 5000, including zero-hour records. Fixed hours are the reviewed page-specific values. |
| required-choices.csv | 203 selected required menus. Hours can vary. Options may be paired, repeated or mutually exclusive. Never sum an entire menu. |
| shared-groups.csv | Every academic code fixed in multiple degrees with the full group of programs that require it. |
| catalog-courses.csv | Catalog details for the 1,805 referenced codes, including prerequisites and links to subject pages. |
| program-text.csv | The program overview and the exact focused text sent to the model. |
| skill-evidence.csv and skill-dictionary.json | Literal phrase for each course and skill match, plus the 482-label vocabulary. |
| sensitivity.csv | Alternative minimums for shared hours, coverage, skills and program similarity. |
| scope.csv and scope.json | Inclusion decisions and source checks, including combined degrees and selected non-MS titles. |
| model.json, summary.json and checksums.sha256 | Model revision, snapshot counts and byte-level integrity checks. |

## How to read a pair

**Population.** The official [graduate catalog](https://catalog.northeastern.edu/graduate/), [A–Z index](https://catalog.northeastern.edu/azindex/), sitemap and [course descriptions](https://catalog.northeastern.edu/course-descriptions/) are the only curriculum data. The A–Z and sitemap agreed on 821 graduate URLs. Count each standalone Master of Science degree once. Combine campuses, entry variants, majors and concentrations with their parent. Retain all 94 families for comparison. Set aside seven doctoral pathways and two future admissions programs for the main 85-program review. Seven joint or combined pages are recorded separately. The Direct Entry Nursing page covers the prelicensure phase and is retained in the inventory only. The remaining 223 pages feed the measures. A general review flag does not certify that a program is actively recruiting.

**Requirements.** A fixed code must be required in every reviewed graduate route. We use the lowest required hours for each code across routes, then the lower of the two degree values for shared credit. EESC 6500 is a one-hour career course and is reported separately. Fixed coverage is the shared hours divided by each side’s fixed hours. A program can have zero fixed codes and still require substantial work. If either side has no measured fixed block, common fixed hours are zero and coverage of the empty side is undefined. A common option is fixed or in a reviewed required choice group on every route of both degrees, with at least one side flexible. Such options can overlap the fixed-to-listed columns.

**Listings.** These are the union of individual positive-hour codes linked in the curriculum across routes. They include optional co-op preparation, bridges, concentrations, research and electives. Unenumerated subject ranges, approvals and equivalences are not expanded. An unlisted course might still be allowed. A shared listing need not be available to one student or at one campus. Page comparisons use the same counting convention. A code can be fixed on one page and optional in the family.

**Semantic similarity.** The focused measure uses the degree name and up to four substantive opening text blocks capped at 1,500 characters, omitting short headings, contacts and common administrative sections. We also score longer overviews to expose sensitivity to policy language. We removed code patterns and web and email addresses. The all-mpnet-base-v2 encoder uses 768 dimensions with chunks up to 320 tokens. Normalize each chunk, average by token count, normalize, then average distinct page inputs per family equally and normalize again. The course measure normalizes the unweighted mean of fixed course title and description vectors. Cosine equals the dot product between normalized vectors. Scores need not be positive. For a cosine distance use 1 minus cosine. The closest distinct pair considers only nonshared fixed codes with substantive comparable descriptions. It suggests a syllabus check, never automatic equivalence.

**Skills.** Match case-insensitive, bounded vocabulary patterns to titles and descriptions, excluding standard prerequisite and assumed-knowledge sentences. Jaccard equals shared labels divided by unique labels on either side. The same calculation compares course sets. We supply both fixed and broader skill results, plus labels remaining after the identical fixed courses are removed. The fixed skills and text reuse course material and are correlated. Absence of a tag does not prove absence of a skill. Manual review is essential. Of 1,744 positive-hour codes in the graduate comparisons, 1,110 have at least one matched label. They use 390 of the 482 vocabulary labels.

**Review rules.** On the 3,570 general comparisons, flag a pair if it has at least eight shared fixed hours, or at least five common listings and an introduction cosine of at least 0.80, or at least five common listings with course Jaccard at least 0.40 and listed skill Jaccard at least 0.50. These groups contain eight, four and eight pairs respectively, with fourteen distinct pairs in total. All are discussed. The worksheet also covers a mathematics advising pilot and cross-code biostatistics review.

**Merger sensitivity.** The illustrative test requires at least eight shared fixed hours, 75% coverage on both sides, 0.50 fixed skill Jaccard and 0.80 introduction cosine. No pair passes. Even the hours-only requirement of 60% on both sides with at least eight common hours yields zero cases. At 50% five pairs qualify on hours alone. Only 68 of the 85 degrees have any universal academic code. A flexible degree needs a separate route-by-route review. These cutoffs are choices for this analysis and are not institutional requirements.

