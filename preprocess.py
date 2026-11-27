import io
import zipfile
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="OpenAlex Topic Router",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 OpenAlex Taxonomy Router & Chunker")
st.caption(
    "Preprocess OpenAlex + Clarivate literature exports for Step 1 review commissioning "
    "while preserving all original columns and DOIs."
)


# ============================================================
# HELPERS
# ============================================================
def parse_top_topics(val):
    if pd.isna(val):
        return []
    return [t.strip() for t in str(val).split(";") if t.strip()]


def compute_umbrella_presence(df, umbrella_topics):
    """Calculate per-journal share of articles having umbrella topic at #1 vs #2/#3."""
    umbrella_set = set(umbrella_topics)
    records = []

    for journal, grp in df.groupby("Source Title"):
        total = len(grp)
        in_primary = 0
        in_secondary_only = 0

        for _, row in grp.iterrows():
            pt = str(row["primary_topic"]).strip()
            top_list = parse_top_topics(row["TopicsTopN"])
            if pt in umbrella_set:
                in_primary += 1
            elif any(t in umbrella_set for t in top_list):
                in_secondary_only += 1

        any_umbrella = in_primary + in_secondary_only
        records.append(
            {
                "Journal": journal,
                "Total Articles": total,
                "Umbrella is #1 (Primary)": in_primary,
                "#1 Share (%)": round(in_primary / total * 100, 1) if total else 0.0,
                "Umbrella is #2 or #3": in_secondary_only,
                "#2/#3 Share (%)": round(in_secondary_only / total * 100, 1) if total else 0.0,
                "Total Umbrella Share (%)": round(any_umbrella / total * 100, 1) if total else 0.0,
            }
        )

    res = pd.DataFrame(records).sort_values("Total Articles", ascending=False)
    return res


def apply_routing(
    df,
    umbrella_topics,
    core_journals,
    broad_journals,
    min_cluster_size,
    misc_label="Emerging & Cross-Cutting Mechanisms",
):
    work = df.copy()
    umbrella_set = set(umbrella_topics)

    if "Raw_PrimaryTopic" not in work.columns:
        work["Raw_PrimaryTopic"] = work["primary_topic"]

    work["_parsed_topics"] = work["TopicsTopN"].apply(parse_top_topics)

    keep_mask = []
    resolved_topics = []
    routing_notes = []

    for _, row in work.iterrows():
        journal = str(row["Source Title"]).strip()
        raw_pt = str(row["Raw_PrimaryTopic"]).strip()
        top_list = row["_parsed_topics"]

        is_core = journal in core_journals
        is_broad = journal in broad_journals
        has_umbrella_anywhere = any(t in umbrella_set for t in top_list) or (
            raw_pt in umbrella_set
        )

        # 1. Journal filtering
        if not is_core and not is_broad:
            keep_mask.append(False)
            resolved_topics.append(None)
            routing_notes.append("Excluded journal")
            continue

        if is_broad and not has_umbrella_anywhere:
            keep_mask.append(False)
            resolved_topics.append(None)
            routing_notes.append("Broad journal without umbrella topic")
            continue

        # 2. Topic promotion if primary_topic is an umbrella topic
        keep_mask.append(True)
        if raw_pt in umbrella_set:
            non_umbrella = [t for t in top_list if t not in umbrella_set]
            if non_umbrella:
                resolved_topics.append(non_umbrella[0])
                routing_notes.append("Promoted #2 topic from TopicsTopN")
            else:
                resolved_topics.append(raw_pt)
                routing_notes.append("Kept umbrella (no secondary topic available)")
        else:
            resolved_topics.append(raw_pt)
            routing_notes.append("Kept original primary_topic")

    work["Routing_Note"] = routing_notes
    work["primary_topic"] = resolved_topics

    filtered = work[keep_mask].copy()
    filtered.drop(columns=["_parsed_topics"], inplace=True)

    # 3. Bucket small clusters into cross-cutting group
    counts = filtered["primary_topic"].value_counts()
    small_topics = set(counts[counts < min_cluster_size].index)

    filtered["PreBucket_Topic"] = filtered["primary_topic"]
    filtered.loc[
        filtered["primary_topic"].isin(small_topics), "primary_topic"
    ] = misc_label

    # Sort so identical clusters stay contiguous for chunking
    sort_cols = [
        c for c in ["primary_topic", "Source Title", "Article Title"] if c in filtered.columns
    ]
    filtered.sort_values(by=sort_cols, inplace=True)
    filtered.reset_index(drop=True, inplace=True)
    return filtered, work


def create_cluster_safe_chunks(df, target_chunk_size):
    """
    Pack whole primary_topic groups into chunks using First-Fit Decreasing
    so no primary_topic is ever split across files and chunk sizes stay balanced.
    """
    if target_chunk_size <= 0 or len(df) <= target_chunk_size:
        meta = [
            {
                "Chunk": "chunk_1.csv",
                "Articles": len(df),
                "Topic Clusters": df["primary_topic"].nunique(),
                "Included Topics": ", ".join(df["primary_topic"].value_counts().index.tolist()),
            }
        ]
        return [("chunk_1.csv", df)], pd.DataFrame(meta)

    # Sort topic groups from largest to smallest
    topic_groups = [
        (topic, grp)
        for topic, grp in df.groupby("primary_topic", sort=False)
    ]
    topic_groups.sort(key=lambda x: len(x[1]), reverse=True)

    bins = []  # each item: {"rows": int, "parts": list[df], "topics": list[str]}

    for topic, grp in topic_groups:
        grp_len = len(grp)
        placed = False
        for b in bins:
            if b["rows"] + grp_len <= target_chunk_size:
                b["parts"].append(grp)
                b["topics"].append(f"{topic} ({grp_len})")
                b["rows"] += grp_len
                placed = True
                break
        if not placed:
            bins.append(
                {
                    "rows": grp_len,
                    "parts": [grp],
                    "topics": [f"{topic} ({grp_len})"],
                }
            )

    chunks = []
    meta_rows = []
    for i, b in enumerate(bins, start=1):
        fname = f"chunk_{i}.csv"
        chunk_df = pd.concat(b["parts"], ignore_index=True)
        chunks.append((fname, chunk_df))
        meta_rows.append(
            {
                "Chunk": fname,
                "Articles": b["rows"],
                "Topic Clusters": len(b["topics"]),
                "Included Topics": "; ".join(b["topics"]),
            }
        )

    return chunks, pd.DataFrame(meta_rows)


# ============================================================
# FILE UPLOAD & SIDEBAR PARAMETERS
# ============================================================
uploaded_file = st.file_uploader(
    "Upload source literature CSV (with OpenAlex taxonomy)",
    type=["csv"],
)

if uploaded_file is None:
    st.info("Upload your CSV file to inspect taxonomy distributions and configure routing.")
    st.stop()

df = pd.read_csv(uploaded_file)

required_cols = {"Source Title", "primary_topic", "TopicsTopN"}
missing = required_cols - set(df.columns)
if missing:
    st.error(f"Missing required columns: {', '.join(missing)}")
    st.stop()

st.success(f"Loaded **{len(df):,} articles** across **{df['Source Title'].nunique()} journals**.")

st.sidebar.header("⚙️ Routing & Threshold Parameters")

all_topics = df["primary_topic"].value_counts().index.tolist()
default_umbrella = [all_topics[0]] if all_topics else []

umbrella_topics = st.sidebar.multiselect(
    "Umbrella `primary_topic`(s) to unpack (optional)",
    options=all_topics,
    default=[],
    help="Leave empty for broad-scope journals (e.g. Advanced Science). Select mega-topics for niche journals.",
)

all_journals = df["Source Title"].value_counts().index.tolist()

core_journals = st.sidebar.multiselect(
    "Core Niche Journals (Keep 100% of articles)",
    options=all_journals,
    default=[],
)

remaining_journals = [j for j in all_journals if j not in core_journals]
broad_journals = st.sidebar.multiselect(
    "Broad-Scope Journals (Keep only if umbrella is in TopicsTopN)",
    options=remaining_journals,
    default=[],
)


min_cluster_size = st.sidebar.slider(
    "Minimum articles per topic cluster",
    min_value=1,
    max_value=30,
    value=5,
    help="Clusters smaller than this threshold are merged into a cross-cutting bucket.",
)

misc_bucket_name = st.sidebar.text_input(
    "Small-cluster bucket name",
    value="Emerging & Cross-Cutting Mechanisms",
)

target_chunk_size = st.sidebar.number_input(
    "Target articles per CSV chunk (0 = single file)",
    min_value=0,
    max_value=5000,
    value=250,
    step=50,
    help="Splits output into chunks without breaking any primary_topic cluster across files.",
)

# ============================================================
# 1. RAW DISTRIBUTION & UMBRELLA PRESENCE EXPLORER
# ============================================================
# ============================================================
# 1. RAW DISTRIBUTION & UMBRELLA PRESENCE EXPLORER
# ============================================================
with st.expander("📊 Raw Corpus Distribution & Umbrella Signal (Before Filtering)", expanded=True):
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Journal Summary & Dominant `primary_topic`**")
        j_rows = []
        for journal, grp in df.groupby("Source Title"):
            tot = len(grp)
            vc = grp["primary_topic"].value_counts()
            top1_topic = vc.index[0] if len(vc) > 0 else "—"
            top1_pct = round(vc.iloc[0] / tot * 100, 1) if len(vc) > 0 else 0.0
            j_rows.append(
                {
                    "Journal": journal,
                    "Articles": tot,
                    "Corpus Share (%)": round(tot / len(df) * 100, 1),
                    "#1 primary_topic": top1_topic,
                    "#1 Topic Share (%)": top1_pct,
                }
            )
        journal_summary_df = pd.DataFrame(j_rows).sort_values("Articles", ascending=False)
        st.dataframe(journal_summary_df, use_container_width=True, hide_index=True, height=250)

    with col_b:
        st.markdown("**Overall Top `primary_topic` Values (All Journals)**")
        topic_dist = (
            df["primary_topic"]
            .value_counts()
            .rename_axis("primary_topic")
            .reset_index(name="Articles")
        )
        topic_dist["Share (%)"] = (topic_dist["Articles"] / len(df) * 100).round(1)
        st.dataframe(topic_dist, use_container_width=True, hide_index=True, height=250)

    # Interactive primary_topic Bar Chart filtered by Journal
    st.markdown("**Top `primary_topic` Distribution by Journal**")
    journal_filter_options = ["All Journals (Cumulative)"] + journal_summary_df["Journal"].tolist()
    c_sel, c_top = st.columns([1, 2])
    selected_journal_chart = c_sel.selectbox(
        "Filter chart by journal",
        options=journal_filter_options,
        index=0,
    )
    top_n = c_top.slider("Top N topics to plot", min_value=5, max_value=30, value=15)

    if selected_journal_chart == "All Journals (Cumulative)":
        chart_source = df
    else:
        chart_source = df[df["Source Title"] == selected_journal_chart]

    tax_chart_df = (
        chart_source["primary_topic"]
        .value_counts()
        .head(top_n)
        .rename_axis("primary_topic")
        .reset_index(name="Articles")
    )
    st.bar_chart(tax_chart_df, x="primary_topic", y="Articles", horizontal=True)

    # Umbrella presence across journals (shown once an umbrella is chosen in sidebar)
    if umbrella_topics:
        st.markdown("**Selected Umbrella Presence Across Journals (`TopicsTopN`)**")
        umb_presence_df = compute_umbrella_presence(df, umbrella_topics)
        st.dataframe(umb_presence_df, use_container_width=True, hide_index=True)

    # Pre-Routing Treemap
    st.divider()
    st.markdown("**Pre-Routing Journal × `primary_topic` Treemap** *(click any box to zoom)*")
    tm_top_k = st.slider(
        "Top N topics shown per journal (smaller ones grouped as 'Other topics')",
        min_value=3,
        max_value=25,
        value=10,
    )

    tm_df = df[["Source Title", "primary_topic"]].dropna().copy()
    tm_counts = (
        tm_df.groupby(["Source Title", "primary_topic"])
        .size()
        .reset_index(name="Articles")
        .sort_values(["Source Title", "Articles"], ascending=[True, False])
    )
    tm_counts["rank"] = tm_counts.groupby("Source Title").cumcount()
    tm_counts["primary_topic"] = tm_counts.apply(
        lambda r: r["primary_topic"] if r["rank"] < tm_top_k else "Other topics", axis=1
    )
    tm_grouped = tm_counts.groupby(["Source Title", "primary_topic"], as_index=False)["Articles"].sum()

    fig_pre = px.treemap(
        tm_grouped,
        path=[px.Constant("All Journals"), "Source Title", "primary_topic"],
        values="Articles",
        color="Source Title",
    )
    fig_pre.update_traces(textinfo="label+value+percent parent")
    fig_pre.update_layout(margin=dict(t=25, l=5, r=5, b=5), height=480)
    st.plotly_chart(fig_pre, use_container_width=True)



#####
with st.expander("📝 Routing Logic & Notes"):
    
 
    st.markdown(
        """
        This tool prepares literature exports which have the OpenAlex taxonomy columns for **Step 1** of the Review Commissioning workflow. 
        When commissioning for a niche journal (e.g., *Developmental Dynamics*), OpenAlex tends to assign a single mega-topic 
        (e.g., *Developmental Biology and Gene Regulation*) to most articles. Without unpacking that umbrella, Step 1 ends up 
        with one giant, unfocused cluster instead of actionable sub-topics.
        """
    )

    st.subheader("1. Two-Tier Journal Filtering")
    st.markdown(
        """
        * **Core Niche Journals:** 100% of articles are retained because the journal's scope guarantees relevance.
        * **Broad-Scope Journals** *(e.g., Biology Open)*: Articles are kept **only if** the selected umbrella topic appears anywhere 
          in `primary_topic` or `TopicsTopN` (positions #1, #2, or #3). Off-scope articles are discarded.
        * **Unselected Journals:** Any journal not assigned to either tier is excluded.
        """
    )

    st.subheader("2. Umbrella Unpacking (Topic Promotion)")
    st.markdown(
        """
        * **When `primary_topic` IS the selected umbrella:** The app promotes the **first non-umbrella topic** from `TopicsTopN` 
          (usually the #2 topic) into `primary_topic` so Step 1 can form granular sub-clusters.
        * **When `primary_topic` is NOT the umbrella:** The article's original `primary_topic` is kept as-is, since it is already specific.
        * **Data Safety:** The original OpenAlex `primary_topic` is always backed up in a new column called `Raw_PrimaryTopic`, 
          and all original DOIs and metadata columns remain untouched for **Step 4** recovery.
        """
    )

    st.subheader("3. Long-Tail Bucketing")
    st.markdown(
        """
        * Step 1 requires **at least 3 supporting articles** to propose a viable Review topic.
        * Any resolved topic cluster with fewer articles than the **Minimum articles per topic cluster** threshold is grouped into a 
          single catch-all cluster (default: `Emerging & Cross-Cutting Mechanisms`).
        * The pre-bucket label is preserved in `PreBucket_Topic`, and the full `TopicsTopN` string remains visible to Step 1 so it can 
          still detect cross-cutting methodological or mechanistic themes.
        """
    )

    st.subheader("4. Cluster-Safe CSV Chunking")
    st.markdown(
        """
        * Large corpora (1,000+ papers) work best in Step 1 when split into batches of roughly **250–400 papers**.
        * Before splitting, the dataset is sorted by the resolved `primary_topic`.
        * Chunks are cut **only at topic boundaries**—a single `primary_topic` cluster is never split across two CSV files.
        """
    )

    st.subheader("Summary Decision Matrix")
    logic_table = pd.DataFrame(
        [
            {
                "Journal Tier": "Core Niche",
                "Umbrella Position": "#1 (Primary Topic)",
                "Action": "Keep",
                "Grouping Topic Used": "#2 topic promoted from TopicsTopN",
            },
            {
                "Journal Tier": "Core Niche",
                "Umbrella Position": "#2, #3, or Absent",
                "Action": "Keep",
                "Grouping Topic Used": "Original primary_topic",
            },
            {
                "Journal Tier": "Broad-Scope",
                "Umbrella Position": "#1 (Primary Topic)",
                "Action": "Keep",
                "Grouping Topic Used": "#2 topic promoted from TopicsTopN",
            },
            {
                "Journal Tier": "Broad-Scope",
                "Umbrella Position": "#2 or #3 in TopicsTopN",
                "Action": "Keep",
                "Grouping Topic Used": "Original primary_topic",
            },
            {
                "Journal Tier": "Broad-Scope",
                "Umbrella Position": "Absent",
                "Action": "Discard",
                "Grouping Topic Used": "— (Excluded as off-scope)",
            },
            {
                "Journal Tier": "Any Kept Paper",
                "Umbrella Position": "Final cluster < Min Size",
                "Action": "Keep & Merge",
                "Grouping Topic Used": "Small-cluster bucket name",
            },
        ]
    )
    st.table(logic_table)



# ============================================================
# 2. RUN ROUTING & DISPLAY RESULTS
# ============================================================

if not core_journals and not broad_journals:
    st.info(
        "👈 **Configure your journal tiers in the left sidebar** to run routing and chunking "
        "(inspect the Raw Corpus Distribution above first to spot any umbrella mega-topics)."
    )
    st.stop()

filtered_df, _ = apply_routing(
    df=df,
    umbrella_topics=umbrella_topics,
    core_journals=core_journals,
    broad_journals=broad_journals,
    min_cluster_size=min_cluster_size,
    misc_label=misc_bucket_name,
)

st.divider()
st.subheader("✅ Processed Dataset Summary")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Retained Articles", f"{len(filtered_df):,}", f"-{len(df) - len(filtered_df):,} filtered")
m2.metric("Final Topic Clusters", filtered_df["primary_topic"].nunique())
m3.metric(
    "Promoted Secondary Topics",
    int((filtered_df["Routing_Note"] == "Promoted #2 topic from TopicsTopN").sum()),
)
m4.metric(
    "Bucketed Long-Tail Papers",
    int((filtered_df["primary_topic"] == misc_bucket_name).sum()),
)

res_col1, res_col2 = st.columns(2)

with res_col1:
    st.markdown("**Final Grouping Clusters (`primary_topic`)**")
    final_clusters = (
        filtered_df["primary_topic"]
        .value_counts()
        .rename_axis("Resolved primary_topic")
        .reset_index(name="Articles")
    )
    st.dataframe(final_clusters, use_container_width=True, hide_index=True, height=300)

with res_col2:
    st.markdown("**Retained Articles by Journal & Routing Action**")
    breakdown = (
        filtered_df.groupby(["Source Title", "Routing_Note"])
        .size()
        .reset_index(name="Articles")
        .sort_values("Articles", ascending=False)
    )
    st.dataframe(breakdown, use_container_width=True, hide_index=True, height=300)

# Post-Routing Treemap
# Post-Routing Treemap
st.markdown("**Post-Routing Cluster Treemap** *(verify final cluster balance & journal mix)*")

if umbrella_topics:
    unpacked_str = ", ".join(f"'{u}'" for u in umbrella_topics)
    st.info(
        f"**Why is {unpacked_str} not shown here?** "
        f"Articles with this umbrella topic had their **#2 topic from `TopicsTopN` promoted** "
        f"into `primary_topic` so Step 1 can form granular, actionable review clusters "
        f"(original assignment is preserved in `Raw_PrimaryTopic`)."
    )
    root_label = f"Routed Corpus (Unpacked: {', '.join(umbrella_topics)})"
else:
    root_label = "Routed Corpus"

post_c1, post_c2 = st.columns(2)
post_hierarchy = post_c1.radio(
    "Hierarchy order",
    options=["Topic → Journal", "Journal → Topic"],
    horizontal=True,
)
post_top_n = post_c2.slider(
    "Max topic clusters displayed individually (smaller ones grouped as 'Other')",
    min_value=5,
    max_value=50,
    value=25,
)

post_tm = filtered_df[["primary_topic", "Source Title"]].copy()
top_post_topics = set(post_tm["primary_topic"].value_counts().head(post_top_n).index)
post_tm["Cluster"] = post_tm["primary_topic"].apply(
    lambda x: x if x in top_post_topics else "Other smaller clusters"
)
post_grouped = post_tm.groupby(["Cluster", "Source Title"], as_index=False).size().rename(
    columns={"size": "Articles"}
)

tm_path = (
    [px.Constant(root_label), "Cluster", "Source Title"]
    if post_hierarchy == "Topic → Journal"
    else [px.Constant(root_label), "Source Title", "Cluster"]
)
color_col = "Cluster" if post_hierarchy == "Topic → Journal" else "Source Title"

fig_post = px.treemap(
    post_grouped,
    path=tm_path,
    values="Articles",
    color=color_col,
)
fig_post.update_traces(textinfo="label+value+percent parent")
fig_post.update_layout(margin=dict(t=25, l=5, r=5, b=5), height=520)
st.plotly_chart(fig_post, use_container_width=True)


with st.expander("🔍 Preview Routed Articles"):
    preview_cols = [
        c
        for c in ["Article Title", "Source Title", "Raw_PrimaryTopic", "primary_topic", "Routing_Note", "TopicsTopN"]
        if c in filtered_df.columns
    ]
    st.dataframe(filtered_df[preview_cols], use_container_width=True, hide_index=True)


# ============================================================
# 3. EXPORT
# ============================================================
# ============================================================
# 3. EXPORT
# ============================================================
st.divider()
st.subheader("⬇ Export for Step 1")

chunks, chunk_meta_df = create_cluster_safe_chunks(filtered_df, target_chunk_size)

if len(chunks) > 1:
    st.markdown("**Cluster-Safe Chunk Plan** *(0 `primary_topic` groups split across files)*")
    st.dataframe(chunk_meta_df, use_container_width=True, hide_index=True)

dl1, dl2 = st.columns(2)

with dl1:
    single_csv = filtered_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=f"Download single combined CSV ({len(filtered_df):,} rows)",
        data=single_csv,
        file_name="routed_commissioning_corpus.csv",
        mime="text/csv",
        type="primary",
    )

with dl2:
    if len(chunks) > 1:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, chunk_df in chunks:
                zf.writestr(fname, chunk_df.to_csv(index=False).encode("utf-8-sig"))
        zip_buf.seek(0)

        st.download_button(
            label=f"Download {len(chunks)} cluster-safe chunks (.zip)",
            data=zip_buf,
            file_name="commissioning_chunks.zip",
            mime="application/zip",
        )
    else:
        st.caption("Dataset fits within a single chunk based on your target chunk size.")
