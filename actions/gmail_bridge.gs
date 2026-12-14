// Friday — Strictly Read-Only Gmail Google Apps Script Bridge
// Read-only GmailApp access ONLY (cannot send, delete, or modify emails).
// Deploy as Web App:
//   1. Open https://script.google.com -> New project and paste this script
//   2. Project Settings -> Script Properties -> Add FRIDAY_SECRET = <your generated passphrase>
//   3. Deploy -> New deployment -> Web app (Execute as: Me, Who has access: Anyone)
//   4. Paste the /exec URL + Passphrase into Friday -> General -> Gmail Bridge

function doPost(e) {
  try {
    var body = JSON.parse((e && e.postData && e.postData.contents) ? e.postData.contents : "{}");
    var secret = PropertiesService.getScriptProperties().getProperty("FRIDAY_SECRET") || "";
    if (!secret) {
      return jsonOut({
        status: "error",
        error: "Set FRIDAY_SECRET in Apps Script Project Settings -> Script Properties first."
      });
    }
    if (body.secret !== secret) {
      return jsonOut({ status: "error", error: "Unauthorized" });
    }
    return jsonOut(dispatchGmail(body.action || "", body.params || {}));
  } catch (err) {
    return jsonOut({ status: "error", error: String(err) });
  }
}

function jsonOut(obj) {
  return ContentService
    .createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}

function dispatchGmail(action, params) {
  switch (action) {
    case "test":
      return {
        status: "success",
        data: {
          email: Session.getActiveUser().getEmail() || "connected",
          totalUnread: GmailApp.getInboxUnreadCount(),
          mode: "read-only"
        }
      };
    case "gmail_list_unread":
      return gmailListUnread(params);
    case "gmail_search":
      return gmailSearch(params);
    default:
      return { status: "error", error: "Read-only bridge does not allow action: " + action };
  }
}

function _formatThreads(threads) {
  return threads.map(function (th) {
    var msgs = th.getMessages();
    var latest = msgs[msgs.length - 1];
    var snippet = (latest.getPlainBody() || "").replace(/\s+/g, " ").trim().slice(0, 220);
    return {
      subject: latest.getSubject() || "(No subject)",
      from: latest.getFrom() || "",
      date: String(latest.getDate()),
      unread: th.isUnread(),
      snippet: snippet
    };
  });
}

function gmailListUnread(p) {
  var limit = Math.max(1, Math.min(10, Number(p.limit || 5)));
  var threads = GmailApp.search("is:unread in:inbox", 0, limit);
  return {
    status: "success",
    data: {
      totalUnread: GmailApp.getInboxUnreadCount(),
      emails: _formatThreads(threads)
    }
  };
}

function gmailSearch(p) {
  var limit = Math.max(1, Math.min(10, Number(p.limit || 5)));
  var parts = [];
  if (p.from) parts.push("from:" + p.from);
  if (p.subject) parts.push("subject:" + p.subject);
  if (p.query) parts.push(String(p.query));
  var q = parts.join(" ").trim() || "in:inbox";
  var threads = GmailApp.search(q, 0, limit);
  return {
    status: "success",
    data: {
      query: q,
      emails: _formatThreads(threads)
    }
  };
}
