"""著作権の期間が切れたと確かめられる作曲者の許可リスト。

没年が 1926 年以前の人だけを載せる。2027-01-01 の時点で死後 100 年を超えるので、
日本の死後 70 年と戦時加算、世界でいちばん長い死後 100 年の国の期間も過ぎている。
ここに無い作曲者、不明の作曲者、編曲者の名を並べた欄は通さない。
根拠は docs/rights.md。
"""
from __future__ import annotations

import re
import unicodedata

PD_DEATH_YEAR_MAX = 1926

# (没年, 表記...)。姓だけの表記は、後の時代の同姓の作曲家がいない名前に限る。
COMPOSERS: tuple[tuple[int, str], ...] = (
    (1750, "bach|j s bach|js bach|johann sebastian bach"),
    (1788, "c p e bach|cpe bach|carl philipp emanuel bach"),
    (1759, "handel|g f handel|george frideric handel|george frederic handel|georg friedrich handel"),
    (1741, "vivaldi|a vivaldi|antonio vivaldi"),
    (1767, "telemann|georg philipp telemann"),
    (1757, "domenico scarlatti|d scarlatti"),
    (1695, "henry purcell|h purcell"),
    (1706, "pachelbel|j pachelbel|johann pachelbel"),
    (1713, "arcangelo corelli"),
    (1751, "tomaso albinoni"),
    (1764, "jean philippe rameau"),
    (1643, "claudio monteverdi"),
    (1626, "john dowland"),
    (1809, "haydn|j haydn|joseph haydn|franz joseph haydn"),
    (1791, "mozart|w a mozart|wa mozart|wolfgang amadeus mozart"),
    (1787, "leopold mozart"),
    (1827, "beethoven|l v beethoven|l van beethoven|ludwig van beethoven"),
    (1828, "schubert|f schubert|franz schubert"),
    (1856, "schumann|r schumann|robert schumann"),
    (1896, "clara schumann"),
    (1847, "mendelssohn|f mendelssohn|felix mendelssohn|felix mendelssohn bartholdy"),
    (1849, "chopin|f chopin|frederic chopin|fryderyk chopin|frederic francois chopin"),
    (1886, "liszt|f liszt|franz liszt"),
    (1897, "brahms|j brahms|johannes brahms"),
    (1883, "richard wagner|r wagner"),
    (1901, "giuseppe verdi|g verdi"),
    (1875, "georges bizet|g bizet"),
    (1893, "tchaikovsky|p i tchaikovsky|pyotr ilyich tchaikovsky|peter ilyich tchaikovsky|piotr ilyich tchaikovsky"),
    (1881, "mussorgsky|modest mussorgsky"),
    (1887, "alexander borodin"),
    (1908, "rimsky korsakov|nikolai rimsky korsakov"),
    (1904, "dvorak|a dvorak|antonin dvorak"),
    (1884, "bedrich smetana"),
    (1907, "grieg|e grieg|edvard grieg"),
    (1921, "saint saens|camille saint saens|c saint saens"),
    (1924, "gabriel faure|g faure"),
    (1918, "debussy|c debussy|claude debussy"),
    (1925, "satie|e satie|erik satie"),
    (1924, "puccini|giacomo puccini|g puccini"),
    (1880, "jacques offenbach"),
    (1899, "johann strauss ii|johann strauss jr|johann strauss son"),
    (1849, "johann strauss i|johann strauss sr"),
    (1917, "scott joplin"),
    (1864, "stephen foster|stephen c foster|stephen collins foster"),
    (1832, "muzio clementi|m clementi|clementi"),
    (1857, "carl czerny|c czerny|czerny"),
    (1874, "friedrich burgmuller|johann friedrich franz burgmuller|f burgmuller|burgmuller"),
    (1839, "fernando sor"),
    (1909, "francisco tarrega|f tarrega"),
    (1829, "mauro giuliani"),
    (1841, "ferdinando carulli"),
    (1840, "niccolo paganini|paganini"),
    (1868, "gioachino rossini|gioacchino rossini|rossini|g rossini"),
    (1848, "gaetano donizetti"),
    (1835, "vincenzo bellini"),
    (1869, "hector berlioz"),
    (1890, "cesar franck"),
    (1893, "charles gounod"),
    (1912, "jules massenet"),
    (1909, "isaac albeniz|i albeniz"),
    (1916, "enrique granados"),
    (1915, "alexander scriabin"),
    (1911, "gustav mahler"),
    (1896, "anton bruckner"),
    (1901, "cornelius gurlitt"),
    (1888, "stephen heller"),
    (1832, "friedrich kuhlau"),
    (1900, "charles louis hanon|c l hanon"),
    (1826, "carl maria von weber"),
)
NAMES = {name: year for year, names in COMPOSERS for name in names.split("|")}
# 名前の後ろの生没年だけを外す。数字の無い括弧は、編曲者の名かもしれないので残す。
LIFE_SPAN = re.compile(r"\([^()a-z]*\d{3,4}[^()a-z]*\)")


def normalize_composer(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    plain = LIFE_SPAN.sub(" ", plain)
    plain = re.sub(r"[.\-_]", " ", plain)
    return " ".join(plain.split())


def death_year(composer: str) -> int | None:
    """欄の全体が許可リストの 1 人と一致するときだけ、没年を返す。"""
    name = normalize_composer(composer)
    if name.count(",") == 1:
        last, first = (part.strip() for part in name.split(","))
        name = f"{first} {last}".strip()
    return NAMES.get(name)
