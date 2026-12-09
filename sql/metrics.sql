-- =========================================================
-- YouTube Trending Video - Engagement Metrics Suite
-- =========================================================
-- Table : youtube_trending   (built by: python sql/build_database.py)
-- Engine: SQLite 3.25+ (uses window functions). Every query below runs
--         as-is; `python sql/build_database.py --run` executes them all.
-- Data  : real Kaggle datasnaek/youtube-new (US): 6,351 unique trending
--         videos, Nov 2017 - Jun 2018 (falls back to the calibrated
--         synthetic dataset if data/USvideos.csv is absent).
--
-- Columns:
--   video_id, channel_title, category, publish_time (ISO UTC),
--   trending_date (ISO date, first day on the list), views, likes, dislikes,
--   comment_count (all four from the FIRST trending day),
--   tag_count, like_ratio, dislike_ratio, comment_ratio, engagement_rate,
--   virality_index, publish_hour, publish_weekday (0 = Monday),
--   publish_month, is_weekend, is_peak_hour (14-17 UTC),
--   has_no_comments, has_no_ratings, days_to_trend,
--   channel_total_trending, channel_period_avg_views,
--   channel_period_avg_engagement, is_power_channel (5+ trending videos),
--   viral (first-day views in the top 25% of videos first trending in the same month)
--
-- NOTE: this is a DESCRIPTIVE reporting table. Channel columns are
-- whole-period totals, which is right for reporting but must never be
-- used to train a model (the model uses causal, as-of channel history and
-- labels computed separately per split; see src/features.py).
-- =========================================================


-- ---------------------------------------------------------
-- 1. PLATFORM SUMMARY
-- ---------------------------------------------------------
SELECT
    COUNT(*)                               AS total_videos,
    ROUND(SUM(views) / 1e9, 2)             AS total_views_B,
    ROUND(AVG(views) / 1e6, 3)             AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)   AS avg_engagement_pct,
    ROUND(AVG(like_ratio) * 100, 3)        AS avg_like_ratio_pct,
    ROUND(AVG(dislike_ratio) * 100, 4)     AS avg_dislike_ratio_pct,
    ROUND(AVG(comment_ratio) * 100, 4)     AS avg_comment_ratio_pct,
    ROUND(AVG(viral), 3)                   AS viral_rate
FROM youtube_trending;


-- ---------------------------------------------------------
-- 2. CATEGORY ENGAGEMENT (with an exact median via window functions)
--    View counts are heavily right-skewed, so the median is the
--    fairer "typical video" number; the mean is shown for reference.
-- ---------------------------------------------------------
WITH ranked AS (
    SELECT
        category,
        views,
        ROW_NUMBER() OVER (PARTITION BY category ORDER BY views) AS rn,
        COUNT(*)     OVER (PARTITION BY category)                AS n
    FROM youtube_trending
),
medians AS (
    SELECT category, AVG(views) AS median_views
    FROM ranked
    WHERE rn IN ((n + 1) / 2, (n + 2) / 2)
    GROUP BY category
)
SELECT
    t.category,
    COUNT(*)                                  AS videos,
    ROUND(m.median_views / 1e6, 2)            AS median_views_M,
    ROUND(AVG(t.views) / 1e6, 2)              AS avg_views_M,
    ROUND(AVG(t.engagement_rate) * 100, 3)    AS avg_engagement_pct,
    ROUND(AVG(t.like_ratio) * 100, 3)         AS avg_like_ratio_pct,
    ROUND(AVG(t.virality_index), 4)           AS avg_virality_index,
    ROUND(AVG(t.viral), 3)                    AS viral_rate
FROM youtube_trending AS t
JOIN medians AS m USING (category)
GROUP BY t.category
ORDER BY median_views_M DESC;


-- ---------------------------------------------------------
-- 3. CREATOR TIERS (whole-period trending count per channel)
-- ---------------------------------------------------------
SELECT
    CASE
        WHEN channel_total_trending >= 10 THEN '1. Top Tier (10+)'
        WHEN channel_total_trending >= 5  THEN '2. Mid Tier (5-9)'
        WHEN channel_total_trending >= 2  THEN '3. Rising (2-4)'
        ELSE                                   '4. Long Tail (1)'
    END                                    AS creator_tier,
    COUNT(*)                               AS videos,
    COUNT(DISTINCT channel_title)          AS unique_channels,
    ROUND(AVG(views) / 1e6, 2)             AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)   AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                   AS viral_rate
FROM youtube_trending
GROUP BY creator_tier
ORDER BY creator_tier;


-- ---------------------------------------------------------
-- 4a. PUBLISH HOUR (UTC)
-- ---------------------------------------------------------
SELECT
    publish_hour,
    COUNT(*)                               AS videos,
    ROUND(AVG(views) / 1e6, 3)             AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)   AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                   AS viral_rate,
    CASE WHEN is_peak_hour = 1 THEN 'peak window' ELSE '' END AS peak_flag
FROM youtube_trending
GROUP BY publish_hour
ORDER BY publish_hour;


-- ---------------------------------------------------------
-- 4b. PUBLISH WEEKDAY
-- ---------------------------------------------------------
SELECT
    publish_weekday,
    CASE publish_weekday
        WHEN 0 THEN 'Monday'    WHEN 1 THEN 'Tuesday'
        WHEN 2 THEN 'Wednesday' WHEN 3 THEN 'Thursday'
        WHEN 4 THEN 'Friday'    WHEN 5 THEN 'Saturday'
        WHEN 6 THEN 'Sunday'
    END                                    AS weekday,
    COUNT(*)                               AS videos,
    ROUND(AVG(views) / 1e6, 2)             AS avg_views_M,
    ROUND(AVG(viral), 3)                   AS viral_rate
FROM youtube_trending
GROUP BY publish_weekday
ORDER BY publish_weekday;


-- ---------------------------------------------------------
-- 5. VIRALITY-INDEX QUARTILES
--    Quartiles are computed from the data (NTILE), not hard-coded cut-offs.
-- ---------------------------------------------------------
WITH q AS (
    SELECT *, NTILE(4) OVER (ORDER BY virality_index) AS quartile
    FROM youtube_trending
)
SELECT
    quartile,
    ROUND(MIN(virality_index), 4)                        AS min_index,
    ROUND(MAX(virality_index), 4)                        AS max_index,
    COUNT(*)                                             AS videos,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1)   AS pct_of_total,
    ROUND(AVG(views) / 1e6, 2)                           AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)                 AS avg_engagement_pct
FROM q
GROUP BY quartile
ORDER BY quartile;


-- ---------------------------------------------------------
-- 6. TAG STRATEGY
-- ---------------------------------------------------------
SELECT
    CASE
        WHEN tag_count = 0               THEN '1. 0 tags'
        WHEN tag_count BETWEEN 1 AND 5   THEN '2. 1-5 tags'
        WHEN tag_count BETWEEN 6 AND 15  THEN '3. 6-15 tags'
        WHEN tag_count BETWEEN 16 AND 30 THEN '4. 16-30 tags'
        ELSE                                  '5. 31+ tags'
    END                                    AS tag_bucket,
    COUNT(*)                               AS videos,
    ROUND(AVG(views) / 1e6, 2)             AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)   AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                   AS viral_rate
FROM youtube_trending
GROUP BY tag_bucket
ORDER BY tag_bucket;


-- ---------------------------------------------------------
-- 7. COMMENTS / RATINGS DISABLED
-- ---------------------------------------------------------
SELECT
    has_no_comments,
    has_no_ratings,
    COUNT(*)                               AS videos,
    ROUND(AVG(views) / 1e6, 2)             AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)   AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                   AS viral_rate
FROM youtube_trending
GROUP BY has_no_comments, has_no_ratings
ORDER BY has_no_comments, has_no_ratings;


-- ---------------------------------------------------------
-- 8. CATEGORY x CREATOR TYPE
--    Do power channels (5+ trending videos in the period) out-reach
--    other channels within the same category?
-- ---------------------------------------------------------
SELECT
    category,
    SUM(is_power_channel)                                                          AS power_videos,
    SUM(1 - is_power_channel)                                                      AS other_videos,
    ROUND(AVG(CASE WHEN is_power_channel = 1 THEN views END) / 1e6, 2)             AS power_avg_views_M,
    ROUND(AVG(CASE WHEN is_power_channel = 0 THEN views END) / 1e6, 2)             AS other_avg_views_M,
    ROUND(
        (AVG(CASE WHEN is_power_channel = 1 THEN views END) -
         AVG(CASE WHEN is_power_channel = 0 THEN views END))
        / NULLIF(AVG(CASE WHEN is_power_channel = 0 THEN views END), 0) * 100,
    1)                                                                             AS power_lift_pct
FROM youtube_trending
GROUP BY category
ORDER BY power_lift_pct DESC;


-- ---------------------------------------------------------
-- 9. MONTHLY TREND (by the month a video FIRST TRENDED; some videos
--    were published years before the Nov 2017 - Jun 2018 window)
-- ---------------------------------------------------------
SELECT
    substr(trending_date, 1, 7)            AS trending_month,
    COUNT(*)                               AS videos,
    ROUND(AVG(views) / 1e6, 2)             AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)   AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                   AS viral_rate,
    ROUND(AVG(days_to_trend), 2)           AS avg_days_to_trend
FROM youtube_trending
GROUP BY substr(trending_date, 1, 7)
ORDER BY trending_month;


-- ---------------------------------------------------------
-- 10. TIME TO TREND BY CATEGORY
-- ---------------------------------------------------------
SELECT
    category,
    ROUND(AVG(days_to_trend), 2)                                       AS avg_days_to_trend,
    ROUND(AVG(CASE WHEN days_to_trend <= 1 THEN 1.0 ELSE 0 END), 3)    AS share_within_1_day,
    ROUND(AVG(CASE WHEN days_to_trend <= 7 THEN 1.0 ELSE 0 END), 3)    AS share_within_7_days
FROM youtube_trending
GROUP BY category
ORDER BY avg_days_to_trend;
