"""The novelty search (DECISIONS, 2026-11-30): has Method 4's representation already been published?

Runs six fixed queries (Q6 added before the reading) in PubMed, Europe PMC (preprints; PubMed covers its journal records), arXiv and OpenAlex
(in place of Google Scholar, which has no API) over titles and abstracts, and merges the records into
docs/novelty_search.csv: one row per record (keyed by its normalised title), with every source and query that found
it. The screening columns (category, reason) are filled in by hand; a rerun keeps them and leaves new records blank.

Run: python docs/novelty_search.py [--abstracts <file outside the repository>]
"""
import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).with_name('novelty_search.csv')
HEADERS = {'User-Agent': 'literature-check/1.0'}  # a generic client name, no contact details
MAX = 2000  # a query returning more records than this in one source is too broad to screen

POINTS = ['point cloud', 'point clouds', 'point-cloud', 'point set', 'PointNet', 'DGCNN', 'EdgeConv',
          'dynamic graph CNN', 'geometric deep learning']
SHAPE = POINTS + ['mesh', 'meshes', 'surface mesh', 'tumor surface', 'tumour surface', 'lesion surface',
                  'surface-based', '3D surface', 'surface points', 'boundary points', 'graph neural network',
                  'graph convolutional', 'graph convolution', 'GCN', 'GNN']
BREAST = ['breast']
MRI = ['MRI', 'magnetic resonance', 'DCE']
RESPONSE = ['pathologic complete response', 'pathological complete response', 'pCR', 'neoadjuvant',
            'treatment response', 'therapy response', 'response to chemotherapy']
TUMOUR = ['tumor', 'tumour', 'cancer', 'lesion', 'carcinoma']
OUTCOME = ['response', 'pCR', 'prognosis', 'survival', 'recurrence', 'outcome']
MARGIN = ['peritumoral', 'peri-tumoral', 'peritumour', 'peritumoural', 'tumor margin', 'tumour margin',
          'tumor boundary', 'tumour boundary', 'tumor border', 'tumour border', 'tumor periphery', 'tumour periphery',
          'tumor rim', 'tumour rim', 'tumor-stroma', 'tumour-stroma', 'tumor interface', 'tumour interface']
KINETIC = ['kinetic', 'kinetics', 'wash-in', 'washout', 'wash-out', 'signal enhancement ratio', 'enhancement curve',
           'time-intensity', 'pharmacokinetic', 'perfusion']
PROFILE = ['intensity profile', 'intensity profiles', 'enhancement profile', 'enhancement profiles', 'radial profile',
           'radial profiles', 'radial gradient', 'surface normal', 'normal direction', 'along the normal',
           'boundary profile', 'margin profile', 'margin sharpness', 'ray casting']
UNWRAP = ['polar transform', 'polar transformation', 'polar coordinate', 'polar coordinates', 'polar representation',
          'spherical projection', 'spherical coordinates', 'spherical harmonics', 'spherical map', 'unwrapped',
          'unwrapping', 'unfolded', 'unfolding', 'radial sampling', 'ray-based']
# Each query is a list of blocks: the phrases in a block are joined by OR, the blocks by AND. Q6 was added after the
# first run, before the reading (DECISIONS): a recall check for margins sampled along rays or unwrapped into 2D maps
QUERIES = {'Q1': [SHAPE, BREAST, MRI, RESPONSE], 'Q2': [SHAPE, BREAST, MRI], 'Q3': [POINTS, TUMOUR, OUTCOME],
           'Q4': [MARGIN, KINETIC, BREAST, MRI, RESPONSE], 'Q5': [PROFILE, BREAST, MRI], 'Q6': [UNWRAP, BREAST, MRI]}


def render(query, phrase):
    return ' AND '.join('(' + ' OR '.join(phrase(p) for p in block) + ')' for block in query)


def get(url, params, wait=0.4):
    for attempt in range(4):
        time.sleep(wait * 2 ** attempt)
        r = requests.get(url, params=params, headers=HEADERS, timeout=120)
        if r.status_code not in (429, 500, 502, 503, 504):
            r.raise_for_status()
            return r
    r.raise_for_status()


def checked(source, n):
    if n > MAX:
        raise SystemExit(f'{source}: {n} records, more than {MAX}; the query is too broad to screen')
    return n


def text(element):
    return ' '.join(''.join(element.itertext()).split()) if element is not None else ''


def pubmed(query):
    term = render(query, lambda p: f'"{p}"[tiab]')
    found = get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi',
                {'db': 'pubmed', 'term': term, 'retmax': MAX + 1, 'retmode': 'json', 'tool': 'literature-check'}
                ).json()['esearchresult']
    if found.get('warninglist', {}).get('quotedphrasesnotfound'):
        print('  PubMed: phrases not in its index (they match nothing):', found['warninglist']['quotedphrasesnotfound'])
    ids = found['idlist']
    checked('PubMed', int(found['count']))
    for i in range(0, len(ids), 200):
        root = ET.fromstring(get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',
                                 {'db': 'pubmed', 'id': ','.join(ids[i:i + 200]), 'retmode': 'xml',
                                  'tool': 'literature-check'}).content)
        for item in root.iter('PubmedArticle'):
            article = item.find('MedlineCitation/Article')
            date = article.find('Journal/JournalIssue/PubDate')
            year = text(date.find('Year')) or text(date.find('MedlineDate'))[:4]
            doi = item.find("PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
            yield {'title': text(article.find('ArticleTitle')), 'year': year,
                   'venue': text(article.find('Journal/Title')), 'doi': text(doi),
                   'pmid': text(item.find('MedlineCitation/PMID')),
                   'abstract': ' '.join(text(t) for t in article.iterfind('Abstract/AbstractText'))}


def europepmc(query):
    q = 'SRC:PPR AND ' + render(query, lambda p: f'TITLE:"{p}" OR ABSTRACT:"{p}"')
    cursor = '*'
    while True:
        page = get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',
                   {'query': q, 'format': 'json', 'pageSize': 1000, 'cursorMark': cursor, 'resultType': 'core'}).json()
        checked('Europe PMC', page['hitCount'])
        results = page['resultList']['result']
        for x in results:
            yield {'title': x.get('title', ''), 'year': x.get('pubYear', ''),
                   'venue': (x.get('bookOrReportDetails') or {}).get('publisher', 'preprint'), 'doi': x.get('doi', ''),
                   'abstract': re.sub(r'<[^>]+>', ' ', x.get('abstractText', ''))}
        if not results or page.get('nextCursorMark', cursor) == cursor:
            return
        cursor = page['nextCursorMark']


def arxiv(query):
    ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom',
          'o': 'http://a9.com/-/spec/opensearch/1.1/'}
    root = ET.fromstring(get('https://export.arxiv.org/api/query',
                             {'search_query': render(query, lambda p: f'ti:"{p}" OR abs:"{p}"'), 'start': 0,
                              'max_results': MAX + 1}, wait=3).content)  # arXiv asks for 3 s between calls
    checked('arXiv', int(root.find('o:totalResults', ns).text))
    for e in root.iterfind('a:entry', ns):
        yield {'title': text(e.find('a:title', ns)), 'year': text(e.find('a:published', ns))[:4],
               'venue': text(e.find('x:journal_ref', ns)) or 'arXiv', 'doi': text(e.find('x:doi', ns)),
               'arxiv': text(e.find('a:id', ns)).rsplit('/abs/', 1)[-1], 'abstract': text(e.find('a:summary', ns))}


def works(filter_):
    """Every OpenAlex work matching a filter (numbered pages: cursor paging needs an API key since 2026)."""
    number = 1
    while number:
        page = get('https://api.openalex.org/works', {'filter': filter_, 'per-page': 200, 'page': number}).json()
        checked('OpenAlex', page['meta']['count'])
        for w in page['results']:
            words = w.get('abstract_inverted_index') or {}
            abstract = ' '.join(word for _, word in sorted((i, word) for word, at in words.items() for i in at))
            source = ((w.get('primary_location') or {}).get('source') or {}).get('display_name') or ''
            yield {'title': w.get('display_name') or '', 'year': str(w.get('publication_year') or ''),
                   'venue': source, 'doi': (w.get('doi') or '').removeprefix('https://doi.org/'),
                   'pmid': (w.get('ids') or {}).get('pmid', '').rsplit('/', 1)[-1],
                   'openalex': w['id'].rsplit('/', 1)[-1], 'abstract': abstract}
        number = number + 1 if page['results'] and number * 200 < page['meta']['count'] else 0


def openalex(query):
    return works('title_and_abstract.search:' + render(query, lambda p: f'"{p}"'))


def snowball(row):
    """(tag, record) for the works a record cites and the works citing it, found through OpenAlex."""
    wid = row['openalex']
    for id_type in ('doi', 'pmid'):
        if not wid and row[id_type]:
            r = requests.get(f'https://api.openalex.org/works/{id_type}:{row[id_type]}', headers=HEADERS, timeout=120)
            wid = r.json()['id'].rsplit('/', 1)[-1] if r.ok else ''
    if not wid:
        print(f'  not in OpenAlex, no snowballing: {row["title"][:80]}')
        return
    refs = [w.rsplit('/', 1)[-1] for w in get(f'https://api.openalex.org/works/{wid}', {}).json()['referenced_works']]
    for i in range(0, len(refs), 50):
        yield from ((f'cited-by:{wid}', w) for w in works('openalex:' + '|'.join(refs[i:i + 50])))
    yield from ((f'cites:{wid}', w) for w in works(f'cites:{wid}'))


SOURCES = {'pubmed': pubmed, 'europepmc': europepmc, 'arxiv': arxiv, 'openalex': openalex}
FIELDS = ['title', 'year', 'venue', 'doi', 'pmid', 'arxiv', 'openalex']


def key(title):
    return re.sub(r'[^a-z0-9]', '', re.sub(r'<[^>]+>', '', title).lower())[:150]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--abstracts', type=Path, help='also write the abstracts, for screening, to this JSON file '
                        '(keep it out of the repository)')
    args = parser.parse_args()
    records, abstracts, counts = {}, {}, []

    def add(found, tag):
        k = key(found['title'])
        row = records.setdefault(k, {'key': k, **dict.fromkeys(FIELDS, ''), 'found': []})
        for field in FIELDS:
            row[field] = row[field] or found.get(field, '')
        row['found'].append(tag)
        if len(found['abstract']) > len(abstracts.get(k, '')):
            abstracts[k] = found['abstract']

    for qid, query in QUERIES.items():
        for name, fetch in SOURCES.items():
            n = 0
            for found in fetch(query):
                n += 1
                add(found, f'{name}:{qid}')
            counts.append({'query': qid, 'source': name, 'records': n})
            print(f'{qid} {name}: {n}')
    old = (pd.read_csv(OUT, dtype=str, keep_default_na=False) if OUT.exists()
           else pd.DataFrame(columns=['key', 'category', 'reason', *FIELDS]))
    for _, row in old[old.category.isin(['A', 'B'])].iterrows():  # citations both ways of every A or B record
        for tag, found in snowball(row):
            add(found, f'openalex:{tag}')
    out = pd.DataFrame(list(records.values()))
    out['found'] = out.found.map(lambda f: ' '.join(dict.fromkeys(f)))
    # shortcut: screening of a record no longer found is dropped on a rerun; keep old rows if that ever matters
    out = out.merge(old[['key', 'category', 'reason']], on='key', how='left').fillna({'category': '', 'reason': ''})
    out.sort_values(['category', 'year', 'title'], ascending=[True, False, True]).to_csv(OUT, index=False)
    print(pd.DataFrame(counts).pivot(index='query', columns='source', values='records').to_string())
    print(f'{len(out)} records, {(out.category == "").sum()} unscreened -> {OUT}')
    if args.abstracts:
        args.abstracts.write_text(json.dumps(abstracts, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
