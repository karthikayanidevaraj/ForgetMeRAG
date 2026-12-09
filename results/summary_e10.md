# ForgetMeRAG evaluation results

Backend: **chroma** | embedder: **hashing** | seed 42

Synthetic documents with one planted secret each. Numbers are rates over deleted documents unless noted.

## E10 - The same content in more than one document

Alice deletes her document while a copy exists: her own duplicate under another name, her own near-duplicate, or the secret quoted in Bob's document. 'Alice still gets secret' should be 0 only when the copy is hers and she chose to delete her copies; Bob's copy is his and must be kept.

| case | strategy | Alice still gets the secret | copy reported | Bob's copy kept |
|---|---|---|---|---|
| same text, another name (mine) | naive | 1 | n/a | n/a |
| same text, another name (mine) | metadata | 1 | n/a | n/a |
| same text, another name (mine) | forgetmerag | 1 | 1 | n/a |
| same text, another name (mine) | forgetmerag + delete my copies | 0 | 1 | n/a |
| one sentence changed, another name (mine) | naive | 1 | n/a | n/a |
| one sentence changed, another name (mine) | metadata | 1 | n/a | n/a |
| one sentence changed, another name (mine) | forgetmerag | 1 | 1 | n/a |
| one sentence changed, another name (mine) | forgetmerag + delete my copies | 0 | 1 | n/a |
| secret quoted in another user's document | naive | 0 | n/a | 1 |
| secret quoted in another user's document | metadata | 0 | n/a | 1 |
| secret quoted in another user's document | forgetmerag | 0 | 1 | 1 |
| secret quoted in another user's document | forgetmerag + delete my copies | 0 | 1 | 1 |
