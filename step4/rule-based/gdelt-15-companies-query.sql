WITH firms AS (
  SELECT firm FROM UNNEST([
    'IBM',
    'GOOGLE',
    'MICROSOFT TECH LICENSING',
    'INTEL',
    'NEC',
    'ORIGIN QUANTUM COMPUTING TECH HEFEI',
    'RIGETTI',
    'D WAVE SYSTEMS',
    'IONQ',
    '1QB INFORMATION TECH',
    'QUANTINUUM',
    'IQM FINLAND',
    'PSIQUANTUM',
    'ATOM COMPUTING',
    'QUANTUM MACHINES',
    'ALL_QUANTUM_UNIVERSE'
  ]) AS firm
),
years AS (
  SELECT year FROM UNNEST([2021, 2022, 2023, 2024, 2025, 2026]) AS year
),
grid AS (
  SELECT f.firm, y.year
  FROM firms f
  CROSS JOIN years y
),
raw_filtered AS (
  SELECT
    CAST(FLOOR(DATE / 10000000000) AS INT64) AS year,
    LOWER(IFNULL(SourceCommonName, '')) AS source_domain,
    LOWER(IFNULL(V2Organizations, '')) AS orgs,
    LOWER(IFNULL(DocumentIdentifier, '')) AS url,
    SAFE_CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64) AS tone_net,
    SAFE_CAST(SPLIT(V2Tone, ',')[OFFSET(1)] AS FLOAT64) AS tone_pos,
    SAFE_CAST(SPLIT(V2Tone, ',')[OFFSET(2)] AS FLOAT64) AS tone_neg,
    SAFE_CAST(SPLIT(V2Tone, ',')[OFFSET(3)] AS FLOAT64) AS tone_polarity,
    SAFE_CAST(SPLIT(V2Tone, ',')[OFFSET(6)] AS INT64) AS word_count,
    -- Flag commercial / partnership / HPC deployment context in URL
    IF(
      REGEXP_CONTAINS(
        LOWER(IFNULL(DocumentIdentifier, '')),
        r'(partner|contract|deal|launch|deploy|commercial|customer|cloud|hpc|data-center|datacenter|funding|invest|acquire|acquisition|revenue|earnings)'
      ),
      1, 0
    ) AS is_commercial
  FROM `gdelt-bq.gdeltv2.gkg_partitioned`
  WHERE DATE(_PARTITIONTIME) BETWEEN '2021-01-01' AND '2026-12-05'
    AND (
      LOWER(DocumentIdentifier) LIKE '%quantum%'
      OR LOWER(V2Organizations) LIKE '%quantum%'
      OR LOWER(V2Organizations) LIKE '%rigetti%'
      OR LOWER(V2Organizations) LIKE '%ionq%'
      OR LOWER(V2Organizations) LIKE '%d-wave%'
      OR LOWER(V2Organizations) LIKE '%d wave%'
      OR LOWER(V2Organizations) LIKE '%dwave%'
      OR LOWER(V2Organizations) LIKE '%1qbit%'
      OR LOWER(V2Organizations) LIKE '%1qb %'
      OR LOWER(V2Organizations) LIKE '%quantinuum%'
      OR LOWER(V2Organizations) LIKE '%psiquantum%'
      OR LOWER(V2Organizations) LIKE '%atom computing%'
    )
),
tagged AS (
  -- Global baseline of all quantum-related articles in GDELT per year
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         0 AS is_lead, 'ALL_QUANTUM_UNIVERSE' AS firm
  FROM raw_filtered
  WHERE url LIKE '%quantum%' OR orgs LIKE '%quantum%'

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\b(ibm|international business machines|red hat)\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'IBM'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\b(ibm|international business machines|red hat)\b')
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\b(google|alphabet)\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'GOOGLE'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\b(google|alphabet)\b')
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\bmicrosoft\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'MICROSOFT TECH LICENSING'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\bmicrosoft\b')
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\bintel\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'INTEL'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\bintel\b')
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\bnec\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'NEC'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\bnec\b')
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*origin quantum[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'ORIGIN QUANTUM COMPUTING TECH HEFEI'
  FROM raw_filtered
  WHERE orgs LIKE '%origin quantum%' OR url LIKE '%origin-quantum%'

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\brigetti\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'RIGETTI'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\brigetti\b') OR url LIKE '%rigetti%'

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\b(d[- ]wave|dwave)\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'D WAVE SYSTEMS'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\b(d[- ]wave|dwave)\b') OR REGEXP_CONTAINS(url, r'(d-wave|dwave)')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\bionq\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'IONQ'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\bionq\b') OR url LIKE '%ionq%'

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\b(1qbit|1qb information)\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         '1QB INFORMATION TECH'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\b(1qbit|1qb information)\b') OR REGEXP_CONTAINS(url, r'(1qbit|1qb-information)')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\b(quantinuum|cambridge quantum)\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'QUANTINUUM'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\b(quantinuum|cambridge quantum)\b') OR REGEXP_CONTAINS(url, r'(quantinuum|cambridge-quantum)')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\biqm\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'IQM FINLAND'
  FROM raw_filtered
  WHERE (REGEXP_CONTAINS(orgs, r'\biqm\b') OR REGEXP_CONTAINS(url, r'\biqm\b'))
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*\bpsiquantum\b[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'PSIQUANTUM'
  FROM raw_filtered
  WHERE REGEXP_CONTAINS(orgs, r'\bpsiquantum\b') OR url LIKE '%psiquantum%'

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*atom computing[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'ATOM COMPUTING'
  FROM raw_filtered
  WHERE orgs LIKE '%atom computing%' OR url LIKE '%atom-computing%'

  UNION ALL
  SELECT year, source_domain, tone_net, tone_pos, tone_neg, tone_polarity, word_count, is_commercial,
         IF(REGEXP_CONTAINS(orgs, r'(^|;)[^;]*quantum machines[^;]*,[0-9]{1,3}(;|$)'), 1, 0),
         'QUANTUM MACHINES'
  FROM raw_filtered
  WHERE (orgs LIKE '%quantum machines%' OR url LIKE '%quantum-machines%')
    AND (url LIKE '%quantum%' OR orgs LIKE '%quantum%')
),
agg AS (
  SELECT
    firm,
    year,
    COUNT(*) AS article_vol,
    SUM(is_lead) AS lead_mention_vol,
    SUM(is_commercial) AS commercial_vol,
    COUNT(DISTINCT NULLIF(source_domain, '')) AS unique_outlets,
    ROUND(AVG(word_count), 1) AS avg_word_count,
    ROUND(AVG(tone_net), 4) AS tone_net_mean,
    ROUND(STDDEV_SAMP(tone_net), 4) AS tone_net_std,
    ROUND(AVG(tone_pos), 4) AS tone_pos_mean,
    ROUND(AVG(tone_neg), 4) AS tone_neg_mean,
    ROUND(AVG(tone_polarity), 4) AS tone_polarity_mean
  FROM tagged
  GROUP BY firm, year
)
SELECT
  g.firm,
  g.year,
  IFNULL(a.article_vol, 0) AS article_vol,
  IFNULL(a.lead_mention_vol, 0) AS lead_mention_vol,
  IFNULL(a.commercial_vol, 0) AS commercial_vol,
  IFNULL(a.unique_outlets, 0) AS unique_outlets,
  a.avg_word_count,
  a.tone_net_mean,
  a.tone_net_std,
  a.tone_pos_mean,
  a.tone_neg_mean,
  a.tone_polarity_mean
FROM grid g
LEFT JOIN agg a USING (firm, year)
ORDER BY g.firm ASC, g.year ASC;