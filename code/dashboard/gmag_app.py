"""Main interactive Streamlit workspace for Gmag Filtros.

Run with:
    streamlit run code/dashboard/gmag_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

CURRENT_FILE_PATH = Path(__file__).resolve()
CODE_ROOT = CURRENT_FILE_PATH.parent.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import dashboard.experiment_setup_dashboard as setup_dash
import dashboard.shared as sh
from dashboard.views.explorer_combiner import render_explorer_combiner
from dashboard.views.figure_composer_view import render_figure_composer
from dashboard.views.interactive_profiles import render_interactive_profiles
from dashboard.views.run_transformation_view import render_run_transformation
import modules.interpretation as interp


PAGES: tuple[str, ...] = (
    "Field Explorer & Combiner",
    "Interactive Profiles",
    "Figure Composer",
    "Run Transformation",
    "Experiment Setup",
)


def _render_sidebar() -> tuple[str, Path, str | None, Path | None]:
    """Renders the persistent navigation, dataset, and external CSV sidebar."""
    st.sidebar.title("Gmag Filtros")
    st.sidebar.caption("Interactive Potential-Field Interpretation")

    page = st.sidebar.radio("Workspace", options=list(PAGES), index=0, key="gmag_nav_page")
    st.sidebar.divider()

    # Data root & dataset selection
    with st.sidebar.expander("Data Directory", expanded=False):
        data_root_str = st.text_input(
            "Data Root Path",
            value=str(sh.DEFAULT_DATA_DIR),
            key="gmag_data_root",
        )
    data_dir = Path(data_root_str).expanduser().resolve()

    datasets = interp.discover_datasets(data_dir)
    dataset_options: list[str] = [*datasets, "(External CSVs Only)"]
    default_ds_idx = datasets.index("model5") if "model5" in datasets else 0
    selected_ds = st.sidebar.selectbox(
        "Active Dataset",
        options=dataset_options,
        index=default_ds_idx,
        key="gmag_active_dataset",
    )

    if selected_ds == "(External CSVs Only)" or not datasets:
        dataset_name: str | None = None
        dataset_dir: Path | None = None
    else:
        dataset_name = str(selected_ds)
        dataset_dir = data_dir / dataset_name

    # External CSV loader (upload or local path)
    with st.sidebar.expander("Load External CSV", expanded=False):
        uploaded = st.file_uploader(
            "Upload CSV (X, Y, field...)",
            type=["csv"],
            key="gmag_ext_upload",
        )
        if uploaded is not None:
            upload_dir = sh.get_session_upload_dir()
            dest = upload_dir / uploaded.name
            dest.write_bytes(uploaded.getvalue())
            try:
                entry = sh.build_external_catalog_entry(dest)
                sh.register_external_entry(entry)
                st.success(f"Loaded `{uploaded.name}` ({entry.n_points:,} pts)")
            except Exception as exc:
                st.error(f"Invalid CSV: {exc}")

        ext_path_str = st.text_input(
            "Or Load Local CSV Path",
            value="",
            placeholder="/path/to/survey.csv",
            key="gmag_ext_path",
        )
        if st.button("Add Local CSV", width="stretch") and ext_path_str.strip():
            try:
                entry = sh.build_external_catalog_entry(Path(ext_path_str.strip()).expanduser())
                sh.register_external_entry(entry)
                st.success(f"Added `{entry.path.name}` ({entry.n_points:,} pts)")
            except Exception as exc:
                st.error(f"Could not load CSV: {exc}")

        ext_entries: list[interp.CatalogEntry] = list(st.session_state.get("external_entries", []))
        if ext_entries:
            st.caption(f"Loaded external files ({len(ext_entries)}):")
            for item in ext_entries:
                st.caption(f"• `{item.path.name}` ({len(item.columns)} cols)")
            if st.button("Clear External CSVs", width="stretch"):
                st.session_state["external_entries"] = []
                st.rerun()

    # Active A-B transect status
    pt_a, pt_b = sh.get_active_transect()
    if pt_a is not None and pt_b is not None:
        st.sidebar.divider()
        st.sidebar.markdown("**Active Transect (A → B)**")
        st.sidebar.caption(
            f"A: `({pt_a[0]:.1f}, {pt_a[1]:.1f})`  \n"
            f"B: `({pt_b[0]:.1f}, {pt_b[1]:.1f})`"
        )

    st.sidebar.divider()
    if st.sidebar.button("Refresh Catalog Cache", width="stretch"):
        sh.clear_all_caches()
        st.rerun()

    return str(page), data_dir, dataset_name, dataset_dir


def main() -> None:
    """Entrypoint for the unified Gmag Filtros Streamlit application."""
    st.set_page_config(
        page_title="Gmag Filtros — Interactive Interpretation",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    sh.init_session_state()

    page, data_dir, dataset_name, dataset_dir = _render_sidebar()
    catalog = sh.get_merged_catalog(dataset_dir)

    if page == "Experiment Setup":
        setup_dash.render_experiment_setup(
            data_folder=data_dir,
            selected_model=dataset_name,
            embedded=True,
        )
    elif page == "Field Explorer & Combiner":
        render_explorer_combiner(dataset_name=dataset_name, dataset_dir=dataset_dir, catalog=catalog)
    elif page == "Interactive Profiles":
        render_interactive_profiles(dataset_name=dataset_name, dataset_dir=dataset_dir, catalog=catalog)
    elif page == "Figure Composer":
        render_figure_composer(dataset_name=dataset_name, dataset_dir=dataset_dir, catalog=catalog)
    elif page == "Run Transformation":
        render_run_transformation(dataset_name=dataset_name, dataset_dir=dataset_dir, catalog=catalog)


if __name__ == "__main__":
    main()
