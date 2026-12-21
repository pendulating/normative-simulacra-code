# Example passages

Ten openings of public-domain books from [Project Gutenberg](https://www.gutenberg.org/).
The books are in the public domain in the United States. Each passage is the
first 600-900 characters of the book's first chapter (or letter), with line
breaks unwrapped and the `_italic_` marks removed; no Project Gutenberg header,
footer or license text is included.

| `sample_id` | Book | Author | Source |
|---|---|---|---|
| `pg1342` | Pride and Prejudice | Jane Austen | https://www.gutenberg.org/ebooks/1342 |
| `pg2701` | Moby Dick; Or, The Whale | Herman Melville | https://www.gutenberg.org/ebooks/2701 |
| `pg11` | Alice's Adventures in Wonderland | Lewis Carroll | https://www.gutenberg.org/ebooks/11 |
| `pg1661` | The Adventures of Sherlock Holmes | Arthur Conan Doyle | https://www.gutenberg.org/ebooks/1661 |
| `pg98` | A Tale of Two Cities | Charles Dickens | https://www.gutenberg.org/ebooks/98 |
| `pg1400` | Great Expectations | Charles Dickens | https://www.gutenberg.org/ebooks/1400 |
| `pg1260` | Jane Eyre: An Autobiography | Charlotte Brontë | https://www.gutenberg.org/ebooks/1260 |
| `pg120` | Treasure Island | Robert Louis Stevenson | https://www.gutenberg.org/ebooks/120 |
| `pg84` | Frankenstein; Or, The Modern Prometheus | Mary Wollstonecraft Shelley | https://www.gutenberg.org/ebooks/84 |
| `pg103` | Around the World in Eighty Days | Jules Verne | https://www.gutenberg.org/ebooks/103 |

`passages.parquet` (read by `dagspaces/_template`, `data=example_passages`) and
`passages.csv` hold the same table: `sample_id`, `book_id`, `title`, `author`,
`source_url`, `text`. Make them again from the plain-text files
(`<id>.txt`, e.g. the `raw/` folder of the Gutenberg cache):

```bash
python examples/passages/make_passages.py <raw dir>
```
