// The server resolves the host and enforces its destination policy.
// Never probe the URL from the browser or include it in an error.
export function callbackIssue(value) {
  const url = value?.trim();
  if (!url) return '';
  if (url.length > 2048 || /[^\x20-\x7e]/.test(url)) return 'Use up to 2,048 ASCII characters in the URL.';
  try {
    const parsed = new URL(url);
    if (!/^https:\/\/[^/]/i.test(url) || /[\s\\]/.test(url) || parsed.protocol !== 'https:') return 'Enter a full HTTPS URL.';
    if (parsed.username || parsed.password || url.includes('#')) return 'Remove the username, password or fragment from the URL.';
    return '';
  } catch {
    return 'Enter a full HTTPS URL.';
  }
}

export function callbackLabel(job) {
  switch (job.callback_status) {
    case 'pending': return 'Notification pending';
    case 'delivered': return 'Notification delivered';
    case 'failed': return 'Notification failed';
    default: return '';
  }
}

export function running(job) {
  return job?.status === 'queued' || job?.status === 'in_progress';
}

// Events and list responses race. Never regress a terminal status or
// send the progress meter backwards when an earlier poll arrives late.
export function currentJob(live, next) {
  if (live && running(next) && (!running(live) || live.progress > next.progress ||
    (live.status === 'in_progress' && next.status === 'queued'))) return live;
  // A late video event or older worker may omit delivery information.
  if (live && callbackLabel(live) &&
      (!callbackLabel(next) || (live.callback_status !== 'pending' && next.callback_status === 'pending'))) {
    next = { ...next, callback_status: live.callback_status };
  }
  if (next.callback_url !== undefined || next.callback_secret !== undefined) {
    const { callback_url, callback_secret, ...job } = next;
    return job;
  }
  return next;
}

// A server can reflect a callback address in a rejection. Keep the
// private URL out of messages retained by a view.
export function submissionError(error, notifying) {
  return notifying && /https:/i.test(error.message)
    ? 'The server rejected this submission. Check the callback URL or try without a notification.'
    : error.message;
}
