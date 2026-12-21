"""Shared, non-authoritative presentation of explicit comparison facts.

Builders retain each evidence family's own validation and trust rules. These
views never authorize a signer, replay a score, or change a stored decision.
"""

from invarlock._report.context import _comparison_view as _comparison_view
from invarlock._report.context import comparison_label as comparison_label
from invarlock._report.formatting import display_explanation as display_explanation
from invarlock._report.formatting import display_label as display_label
from invarlock._report.formatting import escape as escape
from invarlock._report.formatting import markdown_text as markdown_text
from invarlock._report.formatting import number as number
from invarlock._report.formatting import terminal_text as terminal_text
from invarlock._report.formatting import visible_controls as visible_controls
from invarlock._report.formatting import xml_text as xml_text
from invarlock._report.handoff import _handoff_footer as _handoff_footer
from invarlock._report.handoff import _handoff_links as _handoff_links
from invarlock._report.handoff import _record_link as _record_link
from invarlock._report.handoff import _review_navigation as _review_navigation
from invarlock._report.html import _detail_content as _detail_content
from invarlock._report.html import render_html as render_html
from invarlock._report.html_assets import _BRAND_MARK as _BRAND_MARK
from invarlock._report.html_assets import _CSS as _CSS
from invarlock._report.html_assets import _REVIEW_NAV_STYLE as _REVIEW_NAV_STYLE
from invarlock._report.html_assets import _REVIEW_STYLE as _REVIEW_STYLE
from invarlock._report.html_metrics import _boundary_html as _boundary_html
from invarlock._report.html_metrics import _check_groups as _check_groups
from invarlock._report.html_metrics import _interval as _interval
from invarlock._report.html_metrics import _score_parts as _score_parts
from invarlock._report.html_review import _comparison_context as _comparison_context
from invarlock._report.html_review import _findings_html as _findings_html
from invarlock._report.html_review import (
    _opening_findings_html as _opening_findings_html,
)
from invarlock._report.html_review import _summary_html as _summary_html
from invarlock._report.interpretation import UNSIGNED_ACTION as UNSIGNED_ACTION
from invarlock._report.interpretation import _findings as _findings
from invarlock._report.interpretation import _interval_reading as _interval_reading
from invarlock._report.interpretation import _interval_summary as _interval_summary
from invarlock._report.interpretation import _result_counts as _result_counts
from invarlock._report.interpretation import _review_action as _review_action
from invarlock._report.interpretation import _status as _status
from invarlock._report.interpretation import _tone as _tone
from invarlock._report.interpretation import decision_label as decision_label
from invarlock._report.interpretation import decision_reading as decision_reading
from invarlock._report.markdown import render_markdown as render_markdown
from invarlock._report.views import AnswerGroup as AnswerGroup
from invarlock._report.views import AuthoredReview as AuthoredReview
from invarlock._report.views import CaseComparison as CaseComparison
from invarlock._report.views import CheckView as CheckView
from invarlock._report.views import IntervalView as IntervalView
from invarlock._report.views import MatchChanges as MatchChanges
from invarlock._report.views import MetricView as MetricView
from invarlock._report.views import ReportView as ReportView
from invarlock._report.views import ScoreView as ScoreView
from invarlock.report_distributions import display_precision as display_precision
from invarlock.report_insights import CaseReview as CaseReview
from invarlock.report_resources import Resource as Resource
