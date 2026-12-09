# YouTube Analytics — Professional Tableau Dashboard Guide

This guide builds a dark-themed, multi-chart executive dashboard.
When finished, it will look like a real analytics product — not a homework assignment.

---

## Before you start — set the dark theme

Do this FIRST, before building any charts. It applies to everything you build after.

1. In Tableau, click **Format** in the top menu bar
2. Click **"Workbook"**
3. A panel opens on the left — find **"Default"** section
4. Click the dropdown next to **"Fonts"** → change font to **Tableau Book** or **Arial**
5. Close this panel

---

## About the data

The extract is built by `python tableau/build_hyper_extract.py` from the shared descriptive
table in `src/bi.py` (the same one behind the SQL database). It is **descriptive**:

- **Channel Trending Count / Channel Avg Views / Channel Avg Engagement / Creator Tier** are
  whole-period totals per channel (how big the channel is over the full Nov 2017 – Jun 2018 window).
- **Is Viral (Top 25% Views)** = top 25% of views among videos that first trended in the same month
  (view counts drift upward over the period, so videos are compared with their contemporaries).
- **Publish Week** in `summary_weekly` is the week a video *first trended* (some real videos were
  published years before the collection window); **First Trending Date** is in the fact table.

That is right for a dashboard, but it is *not* what the model sees: the model uses only each
channel's earlier, already-observed videos and a training-period cutoff (see `src/features.py`).
If `tableauhyperapi` is not installed, the script still writes all five CSVs — connect Tableau to
`youtube_trending_tableau.csv` (plus the `summary_*.csv` files) instead of the `.hyper` file.

---

## STEP 0 — Connect your data (if not done yet)

1. You should see the Data Source screen with 5 tables on the left
2. Drag **"Videos (Extract.Videos)"** onto the middle canvas
3. Click **"Sheet 1"** at the bottom

---

## CHART 1 — KPI Tiles (Big number summary cards)

These are the 4 big numbers at the top of the dashboard — Total Videos, Avg Views, Avg Engagement Rate, Viral Rate.

**Sheet 1 — "KPI: Total Videos"**

1. On the left panel, find **"Video ID"** (blue)
2. Drag it to the middle empty canvas (not Rows or Columns — just the middle)
3. It shows "1,483,650" or similar — ignore that number for now
4. In the Marks panel (left side, below the Columns/Rows bars), click the dropdown that says **"Automatic"** → change it to **"Text"**
5. Now right-click "Video ID" in the canvas → click **"Measure"** → click **"Count (Distinct)"**
6. The number now shows **6,351** — that's the total number of unique videos (real Kaggle US data)
7. Make the number huge: click **"Text"** in the Marks panel → click the three dots (...) → change font size to **72** → Bold → color **White (#FFFFFF)**
8. Double-click the sheet title area at top → type **"Total Videos"** → change font color to **#999999** (grey), size **14**
9. Right-click the sheet tab at bottom → Rename → `KPI_Total`

**Repeat for 3 more KPI sheets:**

**Sheet — "KPI: Avg Views"**
- Drag **"Views"** (green) to the canvas
- In Marks, set type to **"Text"**
- It will show SUM by default — right-click it → Measure → **Average**
- Format the number: right-click → Format → Numbers → Number (Custom) → choose "Millions" or set to 1 decimal place
- Font size 72, Bold, White

Right-click tab → Rename → `KPI_AvgViews`

**Sheet — "KPI: Avg Engagement Rate"**
- Drag **"Engagement Rate"** (green) to canvas
- Marks type → **Text**
- Right-click → Measure → Average
- Right-click → Format → Numbers → Percentage → 2 decimal places
- Font size 72, Bold, color **#FF0000** (YouTube red)

Right-click tab → Rename → `KPI_Engagement`

**Sheet — "KPI: Viral Rate"**
- You need a calculated field. Click **Analysis** in the top menu → **Create Calculated Field**
- Name it: `Viral Rate %`
- In the formula box type exactly:
  ```
  SUM(IF [Is Viral (Top 25% Views)] = "Yes" THEN 1 ELSE 0 END) / COUNT([Video ID])
  ```
- Click OK
- Drag `Viral Rate %` to the canvas
- Marks → Text → font size 72, Bold, color **#FFD700** (gold)
- Format → Numbers → Percentage → 1 decimal place

Right-click tab → Rename → `KPI_Viral`

---

## CHART 2 — Treemap: Which categories dominate?

A treemap shows rectangles sized by views — bigger rectangle = more views. Much more visual than a bar chart.

1. Create a new sheet (click + at bottom) → Rename → `Treemap`
2. Drag **"Category"** (blue) to the canvas
3. Drag **"Views"** (green) to the canvas
4. On the top-right, click **"Show Me"** (a panel opens showing chart type icons)
5. Click the icon that looks like colored rectangles — it's called **"Treemap"** (hover to see the name)
6. Click anywhere outside the Show Me panel to close it

**Now make it colorful:**
7. Drag **"Category"** (blue) onto the **"Color"** box in the Marks panel
8. Click **"Color"** in Marks → **Edit Colors**
9. Each category now gets its own color — click each category name and assign colors:
   - Music → `#FF0000` (red)
   - Entertainment → `#FF6B6B` (light red)
   - Gaming → `#4ECDC4` (teal)
   - Sports → `#45B7D1` (blue)
   - Comedy → `#FFD700` (gold)
   - News & Politics → `#96CEB4` (green)
   - Film & Animation → `#DDA0DD` (purple)
   - How-to & Style → `#F7DC6F` (yellow)
   - Science & Technology → `#82E0AA` (mint)
   - People & Blogs → `#F1948A` (salmon)
   - Travel & Events → `#85C1E9` (sky blue)
   - Education → `#FAD7A0` (peach)
10. Click OK

**Add labels:**
11. Drag **"Category"** onto the **"Label"** box in Marks
12. Drag **"Views"** onto the **"Label"** box too (it will sit next to Category)
13. Click **"Label"** in Marks → check that "Show mark labels" is ticked
14. Change label font: size **11**, Bold, color **White**

**Set dark background:**
15. Click **Format** in top menu → **Shading**
16. Under "Worksheet", click the color box → type `#1A1A1A` in the hex field → Enter

---

## CHART 3 — Scatter Plot: Views vs Engagement Rate

This shows every category as a dot — is high engagement always the same as high views?

1. New sheet → Rename → `Scatter`
2. Drag **"Engagement Rate"** (green) to **Columns**
3. Drag **"Views"** (green) to **Rows**
4. You see one dot. Now drag **"Category"** (blue) to the **"Color"** box in Marks
5. Now drag **"Category"** to the **"Label"** box in Marks — each dot now has a label
6. Make dots bigger: click **"Size"** in Marks → drag the slider to about 70%

**Change chart type to circles:**
7. In Marks dropdown, change "Automatic" to **"Circle"**

**Add a trend line:**
8. Click **Analysis** in the top menu → **Trend Lines** → **Show Trend Lines**
9. Right-click on the trend line that appears → **Edit Trend Lines** → uncheck "Show confidence bands" → OK

**Dark background:**
10. Format → Shading → Worksheet → `#1A1A1A`
11. Format → Lines → set Grid Lines to a dark grey color (`#333333`)

**Format axes:**
12. Right-click the X axis → **Format** → change font color to `#CCCCCC`
13. Right-click the Y axis → **Format** → change font color to `#CCCCCC`

---

## CHART 4 — Dual-Axis Line Chart: Weekly Trends

This shows two things on one chart — how many videos were published each week (bars) AND average views (line). Dual-axis means two Y-axes.

1. New sheet → Rename → `Weekly Trend`
2. First you need a calculated date field. Click **Analysis** → **Create Calculated Field**
   - Name: `Publish Week`
   - Formula: `DATETRUNC('week', [Publish Date])`
   - Click OK
3. Drag **"Publish Week"** (it will appear blue in the left panel) to **Columns**
4. Tableau may show it as "YEAR(Publish Week)" — click the little dropdown arrow on it in the Columns bar → select **"Week Number"** — now it shows weeks

**Add first measure (bar chart for video count):**
5. Drag **"Video ID"** to **Rows**
6. Right-click "Video ID" in Rows → Measure → **Count (Distinct)**
7. In Marks, change chart type from Automatic to **Bar**
8. Click **Color** in Marks → set color to `#FF0000`

**Add second measure (line for views):**
9. Drag **"Views"** (green) to **Rows** — place it to the RIGHT of the Video ID measure
10. Right-click "Views" in Rows → Measure → **Average**
11. Right-click "Views" in Rows again → **Dual Axis**
12. A second Y-axis appears on the right side of the chart
13. Right-click the second Y-axis (right side) → **Synchronize Axis** — uncheck this if it makes the bars tiny
14. Click on the second axis's Marks card (you'll see two Marks cards now — click the one for AVG(Views))
15. Change its chart type to **Line**
16. Set its color to `#FFD700` (gold)
17. Click **Size** → make the line thicker (drag slider right)

**Format:**
18. Format → Shading → `#1A1A1A`
19. Double-click the chart title → type **"Weekly Publishing Volume & Avg Views"**

---

## CHART 5 — Heatmap: When do videos go viral?

A color grid — rows are days, columns are hours, color intensity shows viral rate.

1. New sheet → Rename → `Heatmap`
2. Drag **"Publish Weekday"** (blue) to **Rows**
3. Drag **"Publish Hour"** (blue) to **Columns**

**Reorder days correctly (Mon to Sun):**
4. Right-click "Publish Weekday" in Rows → **Sort** → Manual → drag into this order:
   Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday

**Add color = viral rate:**
5. You need a calculated field: **Analysis** → **Create Calculated Field**
   - Name: `Viral Rate Color`
   - Formula: `AVG(IF [Is Viral (Top 25% Views)] = "Yes" THEN 1.0 ELSE 0.0 END)`
   - Click OK
6. Drag **"Viral Rate Color"** to the **"Color"** box in Marks
7. Change Marks type to **"Square"**
8. Click **Color** → **Edit Colors** → click the color palette dropdown → choose **"Red-Gold"**
   - Check "Reversed" if darker = less (you want brighter = more viral)
   - Click OK

**Add view count labels inside each square:**
9. Drag **"Views"** to **"Label"** in Marks
10. Right-click → Measure → Average
11. Click Label → font size **9**, color White

**Dark background:**
12. Format → Shading → `#1A1A1A`
13. Format → Borders → set Row Divider and Column Divider to dark grey

---

## CHART 6 — Highlight Table: Category Performance Summary

This is a color-coded data table — like Excel conditional formatting, but automatic. Shows every metric for every category at a glance.

1. New sheet → Rename → `Category Table`
2. Drag **"Category"** (blue) to **Rows**
3. Now hold **Ctrl** and click these 4 green measures one by one to select all 4:
   **Views**, **Engagement Rate**, **Like Ratio**, **Virality Index**
4. With all 4 selected, drag them all at once to **Columns**

**Switch to Highlight Table:**
5. Click **Show Me** (top right) → click the icon that looks like a colored grid table → it's called **"Highlight Tables"**
6. Close Show Me

**Set the color scale:**
7. Click **Color** in Marks → **Edit Colors** → choose **"Orange-Gold"** palette → OK

**Format numbers:**
8. Right-click each column header → Format → Numbers:
   - Views → Number → 1 decimal place → Suffix "M" ... actually: right-click → Format → Numbers → Custom → type `#,##0.0,,"M"`
   - Engagement Rate → Percentage → 2 decimal places
   - Like Ratio → Percentage → 2 decimal places
   - Virality Index → Number → 4 decimal places

**Sort rows:**
9. Click the "Views" column header once to sort descending

**Dark background:**
10. Format → Shading → `#1A1A1A`
11. Format → Font → set all text to `#FFFFFF` (white)

---

## CHART 7 — Bar Chart with Reference Line: Creator Tier

Shows the 4 creator tiers as bars, with a reference line showing the overall average.

1. New sheet → Rename → `Creator Tiers`
2. Drag **"Creator Tier"** (blue) to **Rows**
3. Drag **"Views"** (green) to **Columns**
4. Marks type → **Bar**

**Sort correctly:**
5. Right-click Creator Tier in Rows → Sort → Manual → order:
   Top Tier (10+), Mid Tier (5-9), Rising (2-4), Long Tail (1)

**Color bars with gradient by value:**
6. Drag **"Views"** to the **"Color"** box in Marks
7. Click Color → Edit Colors → choose **"Red-Gold"** → check Reversed if needed → OK

**Add the overall average reference line:**
8. Right-click the X-axis (the numbers at the bottom) → **Add Reference Line**
9. Set Value to **Average** → Label to **"Platform Avg"** → Line style → dashed → color `#FFD700`
10. Click OK

**Add value labels on bars:**
11. Drag **"Views"** to **"Label"** in Marks
12. Click Label → click the **"..."** next to font → size 11, Bold, White

**Dark background:**
13. Format → Shading → `#1A1A1A`

---

## ASSEMBLE THE DASHBOARD

Now put everything together on one page.

1. At the bottom, click the **grid icon** ("New Dashboard")
2. In the left panel, under "Size", click the dropdown → choose **"Generic Desktop (1366 x 768)"** or **"Automatic"**
3. Set dashboard background: **Format** → **Dashboard** → Background → click the color box → type `#0F0F0F` → Enter

**Layout (drag sheets from left panel onto canvas):**

```
┌─────────────────────────────────────────────────────────┐
│  [KPI: Total]  [KPI: Avg Views]  [KPI: Engagement]  [KPI: Viral]  │
├───────────────────────┬─────────────────────────────────┤
│                       │                                 │
│     Treemap           │      Scatter Plot               │
│   (Categories)        │   (Views vs Engagement)         │
│                       │                                 │
├───────────────────────┴─────────────────────────────────┤
│              Weekly Trend (Dual-Axis Line+Bar)           │
├─────────────────────────┬───────────────────────────────┤
│       Heatmap           │     Category Table             │
│   (Day × Hour)          │   (Highlight Table)            │
└─────────────────────────┴───────────────────────────────┘
```

**Step by step layout:**

4. From the left panel sheet list, drag **"KPI_Total"** to the TOP of the canvas (a blue line shows where it'll snap)
5. Drag **"KPI_AvgViews"** next to it (right side)
6. Drag **"KPI_Engagement"** next to that
7. Drag **"KPI_Viral"** to complete the top row
8. Drag **"Treemap"** to the middle-left area
9. Drag **"Scatter"** to the middle-right area
10. Drag **"Weekly Trend"** to the full-width area below
11. Drag **"Heatmap"** to the bottom-left
12. Drag **"Category Table"** to the bottom-right

**Remove chart borders and backgrounds (so everything blends into the dark background):**
13. Click on the Treemap → in the top-right corner of that panel, click the dropdown arrow → **"Format Shading"** → set to None or `#0F0F0F`
14. Repeat for every chart panel

**Add dashboard title:**
15. In the left panel, check **"Show Dashboard Title"**
16. Double-click the title → type **"YouTube Trending Video Analytics"**
17. Format: font size **22**, Bold, color **#FF0000**, center aligned

**Make charts interactive (filter each other):**
18. Click on the Treemap chart on your dashboard
19. A small toolbar appears at the top-right of the chart — click the **funnel icon** (Filter)
20. Now clicking any category rectangle in the treemap filters ALL other charts to show only that category

**Add a text annotation in the bottom corner:**
21. From the left panel, drag **"Text"** (under Objects at the bottom of the left panel) to a corner
22. Double-click it → type:
    ```
    Model: Mean ensemble (LR+RF+XGB)  |  Test AUC: 0.718, AP: 0.513 (time split)  |  Dataset: 6,351 videos (Kaggle US)
    Source: Kaggle datasnaek/youtube-new (US trending, Nov 2017 - Jun 2018)
    ```
23. Font size 10, color `#666666` (grey)

---

## SAVE AND PUBLISH

**Save the file:**
1. File → Save As
2. Navigate to your `tableau/` folder
3. File type: **Tableau Packaged Workbook (*.twbx)**
4. Name: `youtube_engagement_dashboard.twbx`
5. Click Save

**Publish to Tableau Public (free, shareable link):**
1. Server → Tableau Public → Save to Tableau Public As
2. Sign in with your Tableau Public account (create free at public.tableau.com if needed)
3. Name: `YouTube Trending Video Analytics`
4. Click Save
5. It opens in your browser — **copy that URL**

**That URL is your portfolio link** — paste it in your GitHub README, LinkedIn, and resume.

---

## PUSH TO GITHUB

After saving `youtube_engagement_dashboard.twbx`:

```bash
git add tableau/youtube_engagement_dashboard.twbx
git add README.md
git commit -m "Add Tableau dashboard: treemap, scatter, heatmap, KPI tiles, highlight table"
git push
```

Then in your `README.md`, replace the line "A Tableau Public link has not been published yet." with your actual Tableau Public URL:
```
📊 Live Dashboard: https://public.tableau.com/app/profile/YOUR_NAME/viz/YouTubeTrendingVideoAnalytics
```

---

## What your finished dashboard contains

| Chart | Type | What it shows |
|---|---|---|
| KPI Tiles | Big number text | Total videos, Avg views, Engagement rate, Viral rate |
| Categories | Treemap | Which categories dominate — sized + colored by views |
| Views vs Engagement | Scatter plot | Do high-view categories also have high engagement? |
| Weekly Trend | Dual-axis line + bar | Publishing volume over time vs average views |
| Publish Window | Heatmap | Which day+hour combos produce the most viral videos |
| Category Summary | Highlight table | All metrics for all categories in one color-coded table |
| Creator Tiers | Bar + reference line | How channel size relates to view performance |
