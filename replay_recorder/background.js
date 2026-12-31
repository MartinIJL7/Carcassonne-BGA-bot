const bgaPages = "https://*.boardgamearena.com/*";

function isBgaReplay(address) {
  if (!address) return false;
  const url = new URL(address);
  const bgaHost = url.hostname === "boardgamearena.com" || url.hostname.endsWith(".boardgamearena.com");
  return url.protocol === "https:" && bgaHost && (
    /^\/(?:tablereplay|gamereview)(?:\/|$)|^\/archive\/replay\//i.test(url.pathname)
    || url.searchParams.has("replayFrom")
  );
}

function isBgaLive(address) {
  if (!address || isBgaReplay(address)) return false;
  const url = new URL(address);
  const bgaHost = url.hostname === "boardgamearena.com" || url.hostname.endsWith(".boardgamearena.com");
  return url.protocol === "https:" && bgaHost && url.searchParams.has("table")
    && /^\/(?:tableview|(?:\d+\/)?carcassonne)\/?$/i.test(url.pathname);
}

async function configurePanel(tabId, address) {
  const options = await chrome.sidePanel.getOptions({ tabId });
  const panel = isBgaReplay(address) ? "panel.html" : isBgaLive(address) ? "live.html" : null;
  if (panel) {
    const path = panel + "?tabId=" + tabId;
    if (options.path !== path || !options.enabled) {
      await chrome.sidePanel.setOptions({ tabId, path, enabled: true });
    }
  } else if (options.path && options.enabled) {
    await chrome.sidePanel.setOptions({ tabId, enabled: false });
  }
}

function configureOpenTabs() {
  chrome.tabs.query({ url: bgaPages }).then(tabs => Promise.all(
    tabs.map(tab => configurePanel(tab.id, tab.url))
  )).catch(console.error);
}

chrome.runtime.onInstalled.addListener(configureOpenTabs);
chrome.runtime.onStartup.addListener(configureOpenTabs);
chrome.tabs.onUpdated.addListener((tabId, change, tab) => {
  if (change.url !== undefined || change.status === "complete") {
    configurePanel(tabId, change.url ?? tab.url).catch(console.error);
  }
});
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(console.error);
