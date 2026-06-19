-- =========================================================
-- YouTube Trending Video — Engagement Metrics Suite
-- =========================================================
-- Table: youtube_trending
-- Source: Calibrated to Kaggle datasnaek/youtube-new (US)
--         40,500 records | Nov 2017 – Jun 2018
--
-- Schema:
--   video_id, channel_title, category, publish_time,
--   views, likes, dislikes, comment_count, tag_count,
--   like_ratio, dislike_ratio, comment_ratio, engagement_rate,
--   virality_index, is_power_creator, channel_trending_count,
--   publish_hour, publish_weekday, is_peak_hour, viral
-- =========================================================


-- ─────────────────────────────────────────────────────────
-- 1. PLATFORM FUNNEL METRICS
--    Impression-level summary across all trending videos
-- ─────────────────────────────────────────────────────────
SELECT
    COUNT(*)                                                     AS total_videos,
    ROUND(SUM(views) / 1e9, 2)                                  AS total_views_B,
    ROUND(AVG(views) / 1e6, 3)                                  AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)                        AS avg_engagement_pct,
    ROUND(AVG(like_ratio) * 100, 3)                             AS avg_like_ratio_pct,
    ROUND(AVG(dislike_ratio) * 100, 4)                          AS avg_dislike_ratio_pct,
    ROUND(AVG(comment_ratio) * 100, 4)                          AS avg_comment_ratio_pct,
    ROUND(
        SUM(CASE WHEN viral = 1 THEN 1 ELSE 0 END) * 1.0
        / COUNT(*), 3
    )                                                           AS viral_rate
FROM youtube_trending;


-- ─────────────────────────────────────────────────────────
-- 2. CATEGORY-LEVEL ENGAGEMENT
--    Engagement hierarchy across content categories
-- ─────────────────────────────────────────────────────────
SELECT
    category,
    COUNT(*)                                        AS videos,
    ROUND(AVG(views) / 1e6, 2)                     AS avg_views_M,
    ROUND(
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY views) / 1e6,
    2)                                              AS median_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)            AS avg_engagement_pct,
    ROUND(AVG(like_ratio) * 100, 3)                 AS avg_like_ratio_pct,
    ROUND(AVG(dislike_ratio) * 100, 4)              AS avg_dislike_ratio_pct,
    ROUND(AVG(virality_index), 4)                   AS avg_virality_index,
    ROUND(AVG(viral), 3)                            AS viral_rate
FROM youtube_trending
GROUP BY category
ORDER BY avg_views_M DESC;

-- SQLite-compatible version (no PERCENTILE_CONT):
SELECT
    category,
    COUNT(*)                              AS videos,
    ROUND(AVG(views) / 1e6, 2)           AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3) AS avg_engagement_pct,
    ROUND(AVG(like_ratio) * 100, 3)      AS avg_like_ratio_pct,
    ROUND(AVG(viral), 3)                 AS viral_rate,
    ROUND(AVG(virality_index), 4)        AS avg_virality_index
FROM youtube_trending
GROUP BY category
ORDER BY avg_views_M DESC;


-- ─────────────────────────────────────────────────────────
-- 3. CREATOR TIER ANALYSIS
--    Power creators vs long-tail channels
-- ─────────────────────────────────────────────────────────
SELECT
    CASE
        WHEN channel_trending_count >= 10 THEN '① Top Tier   (10+ trending)'
        WHEN channel_trending_count >= 5  THEN '② Mid Tier   (5–9 trending)'
        WHEN channel_trending_count >= 2  THEN '③ Rising     (2–4 trending)'
        ELSE                                   '④ Long Tail  (1 trending)'
    END                                            AS creator_tier,
    COUNT(*)                                       AS videos,
    COUNT(DISTINCT channel_title)                  AS unique_channels,
    ROUND(AVG(views) / 1e6, 2)                    AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)           AS avg_engagement_pct,
    ROUND(AVG(like_ratio) * 100, 3)                AS avg_like_ratio_pct,
    ROUND(AVG(viral), 3)                           AS viral_rate
FROM youtube_trending
GROUP BY creator_tier
ORDER BY avg_views_M DESC;


-- ─────────────────────────────────────────────────────────
-- 4. PUBLISH TIME OPTIMIZATION
--    Best hours and days to publish for maximum reach
-- ─────────────────────────────────────────────────────────

-- By hour of day
SELECT
    publish_hour,
    COUNT(*)                           AS videos,
    ROUND(AVG(views) / 1e6, 3)        AS avg_views_M,
    ROUND(AVG(engagement_rate)*100, 3) AS avg_engagement_pct,
    ROUND(AVG(viral), 3)               AS viral_rate,
    CASE WHEN publish_hour BETWEEN 14 AND 17
         THEN '🔴 Peak Window' ELSE '' END AS peak_flag
FROM youtube_trending
GROUP BY publish_hour
ORDER BY avg_views_M DESC
LIMIT 10;

-- By day of week
SELECT
    CASE publish_weekday
        WHEN 0 THEN 'Monday'    WHEN 1 THEN 'Tuesday'
        WHEN 2 THEN 'Wednesday' WHEN 3 THEN 'Thursday'
        WHEN 4 THEN 'Friday'    WHEN 5 THEN 'Saturday'
        WHEN 6 THEN 'Sunday'
    END                                AS weekday,
    COUNT(*)                           AS videos,
    ROUND(AVG(views) / 1e6, 2)        AS avg_views_M,
    ROUND(AVG(viral), 3)               AS viral_rate
FROM youtube_trending
GROUP BY publish_weekday
ORDER BY avg_views_M DESC;


-- ─────────────────────────────────────────────────────────
-- 5. VIRALITY SCORE DISTRIBUTION
--    Segmenting videos into engagement tiers
-- ─────────────────────────────────────────────────────────
SELECT
    CASE
        WHEN virality_index >= 0.22 THEN '🔥 Viral    (index ≥ 0.22)'
        WHEN virality_index >= 0.19 THEN '📈 High     (0.19–0.22)'
        WHEN virality_index >= 0.17 THEN '📊 Mid      (0.17–0.19)'
        ELSE                             '📉 Low      (< 0.17)'
    END                                        AS virality_tier,
    COUNT(*)                                   AS videos,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1) AS pct_of_total,
    ROUND(AVG(views) / 1e6, 2)                AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)       AS avg_engagement_pct
FROM youtube_trending
GROUP BY virality_tier
ORDER BY avg_views_M DESC;


-- ─────────────────────────────────────────────────────────
-- 6. TAG STRATEGY ANALYSIS
--    How tag count correlates with performance
-- ─────────────────────────────────────────────────────────
SELECT
    CASE
        WHEN tag_count = 0        THEN '0 tags'
        WHEN tag_count BETWEEN 1 AND 5  THEN '1–5 tags'
        WHEN tag_count BETWEEN 6 AND 15 THEN '6–15 tags'
        WHEN tag_count BETWEEN 16 AND 30 THEN '16–30 tags'
        ELSE '30+ tags'
    END                                        AS tag_bucket,
    COUNT(*)                                   AS videos,
    ROUND(AVG(views) / 1e6, 2)                AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3)       AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                       AS viral_rate
FROM youtube_trending
GROUP BY tag_bucket
ORDER BY avg_views_M DESC;


-- ─────────────────────────────────────────────────────────
-- 7. COMMENTS/RATINGS DISABLED — IMPACT ON REACH
--    Do restricted videos perform differently?
-- ─────────────────────────────────────────────────────────
SELECT
    has_no_comments,
    has_no_ratings,
    COUNT(*)                              AS videos,
    ROUND(AVG(views) / 1e6, 2)           AS avg_views_M,
    ROUND(AVG(engagement_rate) * 100, 3) AS avg_engagement_pct,
    ROUND(AVG(viral), 3)                 AS viral_rate
FROM youtube_trending
GROUP BY has_no_comments, has_no_ratings
ORDER BY avg_views_M DESC;


-- ─────────────────────────────────────────────────────────
-- 8. CATEGORY × CREATOR TIER CROSS-TAB
--    Which category benefits most from creator authority?
-- ─────────────────────────────────────────────────────────
SELECT
    category,
    ROUND(AVG(CASE WHEN is_power_creator = 1 THEN views ELSE NULL END) / 1e6, 2) AS power_avg_views_M,
    ROUND(AVG(CASE WHEN is_power_creator = 0 THEN views ELSE NULL END) / 1e6, 2) AS regular_avg_views_M,
    ROUND(
        (AVG(CASE WHEN is_power_creator = 1 THEN views ELSE NULL END) -
         AVG(CASE WHEN is_power_creator = 0 THEN views ELSE NULL END))
        / NULLIF(AVG(CASE WHEN is_power_creator = 0 THEN views ELSE NULL END), 0) * 100,
    1)                                                                             AS power_creator_lift_pct
FROM youtube_trending
GROUP BY category
ORDER BY power_creator_lift_pct DESC;
