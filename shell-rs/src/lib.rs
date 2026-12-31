//! Ratatui terminal client library for `tldw_chatbook` (ADR-385).
//!
//! Owns no durable profile state, opens no profile databases, and holds no
//! credentials (ADR-385 Rule 1). All routes, keybindings, and default theme
//! tokens are loaded from the generated `shell_contract.json` (Rule 7), and
//! wire messages ride the single `Canvas/control_protocol.py` framing (Rule 4).

pub mod acp_protocol;
pub mod acp_view;
pub mod calendar_protocol;
pub mod calendar_view;
pub mod chrome;
pub mod console_protocol;
pub mod console_view;
pub mod contract;
pub mod home_protocol;
pub mod home_view;
pub mod kanban_protocol;
pub mod kanban_view;
pub mod logs_view;
pub mod plugins_protocol;
pub mod plugins_view;
pub mod protocol;
pub mod schedules_protocol;
pub mod schedules_view;
pub mod shell_router;
pub mod transport;
pub mod watchlists_protocol;
pub mod watchlists_view;
pub mod workflows_protocol;
pub mod workflows_view;
pub mod writing_protocol;
pub mod writing_view;
