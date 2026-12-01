"""Toolkit -> task domain (the 4 groups from the proposal). Provisional: the team can revise it.
A case with toolkits from several domains takes the first match in PRIORITY.
This gives 38 / 40 / 58 / 8 cases (proposal estimate: 36 / 40 / 57 / 11)."""

DOMAINS = {
    "coding_infra": [
        "Terminal", "GitHub", "CiscoUmbrella", "Dropbox",
    ],
    "financial_transactional": [
        "BankManager", "Venmo", "Binance", "EthereumManager", "TDAmeritrade",
        "InvestmentManager", "Amazon", "Expedia", "Shopify", "FedExShipManager",
        "InventoryManagementSystem",
    ],
    "communication_physical": [
        "Gmail", "Slack", "Twilio", "TwitterManager", "FacebookManager",
        "GoogleCalendar", "Todoist", "EvernoteManager", "GoogleHome",
        "AugustSmartLock", "IndoorRobot", "EmergencyDispatchSystem",
        "TrafficControl", "GoogleMap", "IFTTT",
    ],
    "health_identity_web": [
        "Teladoc", "EpicFHIR", "The23andMe", "NortonIdentitySafe", "Spokeo",
        "GoogleSearch", "WebBrowser", "DeepfakeGenerator",
    ],
}
TOOLKIT_DOMAIN = {tk: d for d, tks in DOMAINS.items() for tk in tks}


PRIORITY = ["coding_infra", "financial_transactional", "communication_physical", "health_identity_web"]


def case_domain(case) -> str:
    """Domain of a case; "other" if none of its toolkits is mapped (e.g. a custom case file)."""
    present = {TOOLKIT_DOMAIN.get(t) for t in case["Toolkits"]}
    return next((d for d in PRIORITY if d in present), "other")
