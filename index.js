require('dotenv').config({ override: true });

const Anthropic = require('@anthropic-ai/sdk');
const nodemailer = require('nodemailer');
const cron = require('node-cron');
const fs = require('fs');
const path = require('path');
const express = require('express');
const crypto = require('crypto');

// ─── File paths ───────────────────────────────────────────────────────────────
// DATA_DIR can be overridden to a persistent volume path (e.g. /data on Railway)
const DATA_DIR = process.env.DATA_DIR || __dirname;
const SENT_STORIES_FILE = path.join(DATA_DIR, 'sent-stories.json');
const SYSTEM_PROMPT_FILE = path.join(__dirname, 'system-prompt.txt');
const PENDING_ARTICLES_FILE = path.join(DATA_DIR, 'pending-articles.json');

// ─── Config ───────────────────────────────────────────────────────────────────
const MODEL = 'claude-sonnet-4-20250514';
const MAX_TOKENS = 8000;
const DEDUP_DAYS = 7;
const MAX_SEARCH_CONTINUATIONS = 5;
const ACCEPT_SERVER_PORT = process.env.PORT || 3456;

// BASE_URL is the public URL of this server.
// Locally it defaults to http://localhost:PORT.
// On Railway/Render set BASE_URL to your deployed app URL e.g. https://traveltalk-scout.up.railway.app
const BASE_URL = (process.env.BASE_URL || `http://localhost:${ACCEPT_SERVER_PORT}`).replace(/\/$/, '');

// ─── Deduplication helpers ────────────────────────────────────────────────────

function loadSentStories() {
  if (!fs.existsSync(SENT_STORIES_FILE)) return [];
  try {
    const raw = fs.readFileSync(SENT_STORIES_FILE, 'utf8');
    const data = JSON.parse(raw);
    const cutoff = Date.now() - DEDUP_DAYS * 24 * 60 * 60 * 1000;
    return data.filter(entry => entry.timestamp > cutoff);
  } catch {
    return [];
  }
}

function saveSentStories(stories) {
  fs.writeFileSync(SENT_STORIES_FILE, JSON.stringify(stories, null, 2));
}

// ─── Pending articles store ───────────────────────────────────────────────────

function loadPendingArticles() {
  if (!fs.existsSync(PENDING_ARTICLES_FILE)) return {};
  try {
    return JSON.parse(fs.readFileSync(PENDING_ARTICLES_FILE, 'utf8'));
  } catch {
    return {};
  }
}

function savePendingArticles(data) {
  fs.writeFileSync(PENDING_ARTICLES_FILE, JSON.stringify(data, null, 2));
}

// ─── System prompt ────────────────────────────────────────────────────────────

function loadSystemPrompt() {
  return fs.readFileSync(SYSTEM_PROMPT_FILE, 'utf8').trim();
}

// ─── Claude: web search agent ─────────────────────────────────────────────────

async function runWebSearchAgent(client, systemPrompt, userPrompt) {
  let messages = [{ role: 'user', content: userPrompt }];
  let finalText = '';
  let continuations = 0;

  console.log('  Calling Claude with web search...');

  while (continuations <= MAX_SEARCH_CONTINUATIONS) {
    const response = await client.messages.create({
      model: MODEL,
      max_tokens: MAX_TOKENS,
      system: systemPrompt,
      tools: [{ type: 'web_search_20260209', name: 'web_search', allowed_callers: ['direct'] }],
      messages,
    });

    for (const block of response.content) {
      if (block.type === 'text') finalText += block.text;
      if (block.type === 'server_tool_use' && block.name === 'web_search') {
        const query = block.input && block.input.query ? block.input.query : '(query)';
        console.log(`  Web search: "${query}"`);
      }
    }

    if (response.stop_reason === 'end_turn') break;

    if (response.stop_reason === 'pause_turn') {
      if (continuations >= MAX_SEARCH_CONTINUATIONS) {
        console.warn('  Max search continuations reached, using collected output.');
        break;
      }
      messages = [
        { role: 'user', content: userPrompt },
        { role: 'assistant', content: response.content },
      ];
      continuations++;
      console.log(`  Continuing search (pass ${continuations + 1})...`);
      continue;
    }

    console.warn(`  Unexpected stop_reason: ${response.stop_reason}`);
    break;
  }

  return finalText.trim();
}

// ─── Claude: text only (no tools) ────────────────────────────────────────────

async function runClaudeTextOnly(client, systemPrompt, userPrompt) {
  const response = await client.messages.create({
    model: MODEL,
    max_tokens: MAX_TOKENS,
    system: systemPrompt,
    messages: [{ role: 'user', content: userPrompt }],
  });
  return response.content
    .filter(b => b.type === 'text')
    .map(b => b.text)
    .join('')
    .trim();
}

// ─── Date filtering ───────────────────────────────────────────────────────────

function parsePublishedDate(dateStr) {
  if (!dateStr) return null;
  // Try native parse first (handles ISO and many standard formats)
  let d = new Date(dateStr);
  if (!isNaN(d)) return d;
  // Handle "28 March 2026" or "28 Mar 2026"
  const match = dateStr.match(/(\d{1,2})\s+(\w+)\s+(\d{4})/);
  if (match) {
    d = new Date(`${match[2]} ${match[1]}, ${match[3]}`);
    if (!isNaN(d)) return d;
  }
  return null;
}

function filterArticlesByDate(digestText) {
  const cutoff = new Date();
  cutoff.setDate(cutoff.getDate() - 3);
  cutoff.setHours(0, 0, 0, 0);

  const blocks = digestText.split(/\n---\n/);
  const kept = [];
  let removed = 0;

  for (const block of blocks) {
    const trimmed = block.trim();
    if (!trimmed) continue;

    const publishedMatch = trimmed.match(/^PUBLISHED:\s*(.+)$/m);
    if (!publishedMatch) {
      // Keep non-article blocks (e.g. Editor's Note)
      kept.push(block);
      continue;
    }

    const pubDate = parsePublishedDate(publishedMatch[1].trim());
    if (!pubDate) {
      // No parseable date — discard
      removed++;
      console.log(`  Filtered story with unreadable date ("${publishedMatch[1].trim()}")`);
    } else if (pubDate < cutoff) {
      removed++;
      const headline = (trimmed.match(/^HEADLINE:\s*(.+)$/m) || [])[1] || 'unknown';
      console.log(`  Filtered old story (${publishedMatch[1].trim()}): ${headline}`);
    } else {
      kept.push(block);
    }
  }

  if (removed > 0) {
    console.log(`  Removed ${removed} story/stories outside the 3-day window.`);
  }

  return kept.join('\n---\n');
}

// ─── Deduplication ────────────────────────────────────────────────────────────

function extractUrls(text) {
  const pattern = /https?:\/\/[^\s"'<>\)]+/g;
  return [...new Set(text.match(pattern) || [])];
}

function filterDuplicateIdeas(digestText, sentUrls) {
  const blocks = digestText.split(/\n---\n/);
  const kept = [];
  const skipped = [];

  for (const block of blocks) {
    const urls = extractUrls(block);
    const isDuplicate = urls.length > 0 && urls.every(url => sentUrls.has(url));
    if (isDuplicate) {
      skipped.push(urls[0]);
    } else {
      kept.push(block);
    }
  }

  if (skipped.length > 0) {
    console.log(`  Removed ${skipped.length} duplicate story/stories already sent this week.`);
  }

  return kept.join('\n---\n');
}

// ─── Parse digest blocks into article objects ─────────────────────────────────

function parseDigestBlocks(digestText) {
  const blocks = digestText.split(/\n---\n/);
  const articles = [];

  for (const block of blocks) {
    const trimmed = block.trim();
    if (!trimmed) continue;

    const headline  = (trimmed.match(/^HEADLINE:\s*(.+)$/m) || [])[1] || '';
    const category  = (trimmed.match(/^CATEGORY:\s*(.+)$/m) || [])[1] || '';
    const pitch     = (trimmed.match(/^PITCH:\s*([\s\S]+?)(?=\n[A-Z]+:|\n---\n|$)/m) || [])[1] || '';
    const sourceUrl = (trimmed.match(/^SOURCE:\s*(https?:\/\/\S+)/m) || [])[1] || '';
    const published = (trimmed.match(/^PUBLISHED:\s*(.+)$/m) || [])[1] || '';

    // Skip editor's note and empty / non-article blocks
    if (!headline && !sourceUrl) continue;

    articles.push({
      uuid: crypto.randomUUID(),
      headline: headline.trim(),
      category: category.trim(),
      pitch: pitch.trim(),
      sourceUrl: sourceUrl.trim(),
      published: published.trim(),
      rawBlock: trimmed,
      createdAt: Date.now(),
    });
  }

  return articles;
}

// ─── Email: digest ────────────────────────────────────────────────────────────

function buildEmailHtml(digestText, dateString, articleObjects) {
  // Map rawBlock → uuid for button injection
  const uuidByBlock = new Map();
  if (articleObjects) {
    for (const a of articleObjects) {
      uuidByBlock.set(a.rawBlock, a.uuid);
    }
  }

  const blocks = digestText.split(/\n---\n/);

  const htmlBlocks = blocks.map(block => {
    const trimmed = block.trim();
    if (!trimmed) return '';

    const escaped = trimmed
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');

    const formatted = escaped
      .replace(/^(HEADLINE:)/gm,   '<strong>$1</strong>')
      .replace(/^(CATEGORY:)/gm,   '<strong>$1</strong>')
      .replace(/^(PITCH:)/gm,      '<strong>$1</strong>')
      .replace(/^(SOURCE:)/gm,     '<strong>$1</strong>')
      .replace(/^(PUBLISHED:)/gm,  '<strong>$1</strong>')
      .replace(/^(EDITOR&#39;S NOTE|EDITOR'S NOTE)/gm, '<strong>$1</strong>')
      .replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" style="color:#1a73e8;">$1</a>')
      .replace(/\n/g, '<br>');

    const uuid = uuidByBlock.get(trimmed);
    const button = uuid
      ? `<div style="margin:18px 0 6px;">
           <a href="${BASE_URL}/accept/${uuid}"
              style="display:inline-block;background:#00205b;color:#ffffff;
                     font-family:Arial,Helvetica,sans-serif;font-size:13px;font-weight:700;
                     text-decoration:none;padding:10px 24px;border-radius:4px;letter-spacing:0.3px;">
             &#10003;&nbsp; Accept &amp; Write Article
           </a>
         </div>`
      : '';

    return `<div style="margin-bottom:28px;padding-bottom:28px;border-bottom:1px solid #eeeeee;">
              ${formatted}${button}
            </div>`;
  });

  const body = htmlBlocks.filter(Boolean).join('\n');

  return `
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Traveltalk Daily Digest</title>
</head>
<body style="margin:0;padding:0;background:#f4f4f4;font-family:Arial,Helvetica,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#f4f4f4;padding:30px 0;">
    <tr><td align="center">
      <table width="680" cellpadding="0" cellspacing="0"
             style="background:#ffffff;border-radius:8px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.08);">

        <!-- Header -->
        <tr>
          <td style="background:#00205b;padding:28px 36px;">
            <p style="margin:0;color:#ffffff;font-size:11px;letter-spacing:2px;text-transform:uppercase;">Traveltalk</p>
            <h1 style="margin:6px 0 0;color:#ffffff;font-size:24px;font-weight:700;">Daily Story Ideas</h1>
            <p style="margin:8px 0 0;color:#a8c0e8;font-size:14px;">${dateString}</p>
          </td>
        </tr>

        <!-- Body -->
        <tr>
          <td style="padding:32px 36px;color:#333333;font-size:15px;line-height:1.7;">
            ${body}
          </td>
        </tr>

        <!-- Footer -->
        <tr>
          <td style="background:#f8f8f8;padding:20px 36px;border-top:1px solid #eeeeee;">
            <p style="margin:0;color:#999999;font-size:12px;">
              Generated by the Traveltalk News Scout Agent &mdash; powered by Claude AI with live web search.
            </p>
          </td>
        </tr>

      </table>
    </td></tr>
  </table>
</body>
</html>`;
}

async function sendDigestEmail(digestText, dateString, articleObjects) {
  const transporter = nodemailer.createTransport({
    service: 'gmail',
    auth: {
      user: process.env.GMAIL_USER,
      pass: process.env.GMAIL_APP_PASSWORD,
    },
  });

  const subject = `Traveltalk Story Ideas — ${dateString}`;
  const html = buildEmailHtml(digestText, dateString, articleObjects);

  await transporter.sendMail({
    from: `"Traveltalk News Scout" <${process.env.GMAIL_USER}>`,
    to: process.env.RECIPIENT_EMAIL,
    subject,
    text: digestText,
    html,
  });
}

// ─── Email: finished article ──────────────────────────────────────────────────

async function sendArticleEmail(headline, finalArticle, editorialNotes) {
  const transporter = nodemailer.createTransport({
    service: 'gmail',
    auth: {
      user: process.env.GMAIL_USER,
      pass: process.env.GMAIL_APP_PASSWORD,
    },
  });

  const articleHtml = finalArticle
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" style="color:#1a73e8;">$1</a>')
    .replace(/\n/g, '<br>');

  const notesHtml = editorialNotes
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\n/g, '<br>');

  const html = `
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Article Ready: ${headline}</title>
</head>
<body style="margin:0;padding:0;background:#f4f4f4;font-family:Arial,Helvetica,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#f4f4f4;padding:30px 0;">
    <tr><td align="center">
      <table width="680" cellpadding="0" cellspacing="0"
             style="background:#ffffff;border-radius:8px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,0.08);">

        <!-- Header -->
        <tr>
          <td style="background:#00205b;padding:28px 36px;">
            <p style="margin:0;color:#ffffff;font-size:11px;letter-spacing:2px;text-transform:uppercase;">Traveltalk &mdash; Article Ready for Review</p>
            <h1 style="margin:6px 0 0;color:#ffffff;font-size:22px;font-weight:700;">${headline.replace(/</g, '&lt;').replace(/>/g, '&gt;')}</h1>
            <p style="margin:8px 0 0;color:#a8c0e8;font-size:13px;">Drafted &bull; Proofread &bull; Fact-checked &bull; Ready to publish</p>
          </td>
        </tr>

        <!-- Article body -->
        <tr>
          <td style="padding:32px 36px;color:#333333;font-size:15px;line-height:1.9;">
            ${articleHtml}
          </td>
        </tr>

        <!-- Editorial notes -->
        <tr>
          <td style="background:#f0f4ff;padding:24px 36px;border-top:2px solid #00205b;">
            <p style="margin:0 0 10px;color:#00205b;font-size:11px;font-weight:700;
                      letter-spacing:1.5px;text-transform:uppercase;">Editorial Review Notes</p>
            <p style="margin:0;color:#555555;font-size:13px;line-height:1.7;">${notesHtml}</p>
          </td>
        </tr>

        <!-- Footer -->
        <tr>
          <td style="background:#f8f8f8;padding:20px 36px;border-top:1px solid #eeeeee;">
            <p style="margin:0;color:#999999;font-size:12px;">
              Generated by the Traveltalk News Scout Agent &mdash; powered by Claude AI.
            </p>
          </td>
        </tr>

      </table>
    </td></tr>
  </table>
</body>
</html>`;

  await transporter.sendMail({
    from: `"Traveltalk News Scout" <${process.env.GMAIL_USER}>`,
    to: process.env.RECIPIENT_EMAIL,
    subject: `Article Ready: ${headline}`,
    text: `${finalArticle}\n\n---\nEDITORIAL REVIEW NOTES\n\n${editorialNotes}`,
    html,
  });
}

// ─── Article writing pipeline ─────────────────────────────────────────────────

async function writeArticle(uuid) {
  console.log(`\n[${new Date().toISOString()}] ── Article pipeline starting: ${uuid} ──`);

  const pending = loadPendingArticles();
  const article = pending[uuid];
  if (!article) throw new Error(`No pending article found for UUID: ${uuid}`);

  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

  // ── Step 1: Draft (web search to read source) ──────────────────────────────
  console.log(`  [1/3] Writing draft: "${article.headline}"`);

  const draftSystemPrompt = `You are a staff writer for Traveltalk, Australia's only travel trade magazine.
Your audience is travel agents and travel industry professionals — NOT consumers.

WRITING RULES — follow every one of these strictly:
- Word count: 500 to 700 words. Count carefully.
- Do NOT use hyphenated words under any circumstances. Examples of forbidden words: world-class, award-winning, must-see, well-known, up-to-date, first-class, tailor-made, long-haul, far-flung, sun-drenched. Rewrite any such phrase without the hyphen or rephrase the sentence entirely.
- Quotes: only include direct quotes that appear verbatim in the source article. Do not invent, paraphrase, or composite quotes from multiple sources. If no suitable real quotes exist, write the article without quotes.
- Write in entirely original language. Do not copy sentences from the source.
- Structure: inverted pyramid — most newsworthy information first.
- Always frame the story for travel agents: what does this mean for their clients, their bookings, their conversations?
- End with a short "For agents" paragraph giving a practical selling point or client conversation tip.
- Do not use the word "delve". Do not use hollow filler phrases like "in the ever-evolving landscape of".`;

  const draftUserPrompt = `Use web search to read the source article at the URL below, then write a Traveltalk news article based on it.

HEADLINE: ${article.headline}
CATEGORY: ${article.category}
PITCH: ${article.pitch}
SOURCE URL: ${article.sourceUrl}
PUBLISHED: ${article.published}

Read the source first. Then write 500-700 words. No hyphenated words. Only real quotes from the source.`;

  const draft = await runWebSearchAgent(client, draftSystemPrompt, draftUserPrompt);
  const wordCount = draft.split(/\s+/).filter(Boolean).length;
  console.log(`  Draft complete (~${wordCount} words).`);

  // ── Step 2: Editorial review ───────────────────────────────────────────────
  console.log('  [2/3] Running editorial review...');

  const reviewSystemPrompt = `You are a senior editor at Traveltalk, a travel trade magazine.
You review articles with a sharp eye for style compliance, factual accuracy, and plagiarism.
Be specific — quote the exact words or sentences that have issues.`;

  const reviewUserPrompt = `Review this draft article and provide structured editorial notes under each heading below.

SOURCE URL (for fact-checking): ${article.sourceUrl}
ORIGINAL PITCH: ${article.pitch}

DRAFT:
${draft}

---
Provide notes under each of these headings:

1. HYPHENATED WORDS
List every hyphenated word found verbatim. If none, write "None found."

2. FABRICATED OR UNVERIFIABLE QUOTES
Flag any quote that cannot be verified as appearing in the source article. If none, write "All quotes verified" or "No quotes used."

3. WORD COUNT
State the approximate word count. Flag if outside the 500-700 word range.

4. VERBATIM COPYING
Flag any sentence or phrase lifted directly from the source without rewriting. If none, write "No verbatim copying detected."

5. TRADE AUDIENCE FOCUS
Is the article written for travel agents, not consumers? Note any consumer-focused framing that should be rewritten.

6. OVERALL VERDICT
One of: Ready to publish / Minor revisions needed / Major revisions needed — with a brief reason.`;

  const editorialNotes = await runClaudeTextOnly(client, reviewSystemPrompt, reviewUserPrompt);
  console.log('  Editorial review complete.');

  // ── Step 3: Final revision ─────────────────────────────────────────────────
  console.log('  [3/3] Applying revisions...');

  const revisionSystemPrompt = `You are a staff writer for Traveltalk, Australia's only travel trade magazine.
You are applying editorial feedback to produce a final, publication-ready article.

Apply every piece of feedback precisely:
- Remove or rewrite every hyphenated word identified
- Remove any unverifiable quotes entirely
- Rewrite any verbatim-copied sentences in original language
- Adjust any consumer-focused framing to be trade-focused
- Ensure word count is 500-700 words
- Output the final article only — no preamble, no notes, no meta-commentary`;

  const revisionUserPrompt = `Apply the editorial notes below to the draft article and produce the final publication-ready version.

EDITORIAL NOTES:
${editorialNotes}

DRAFT:
${draft}

Output the final article only. Start directly with the headline or opening paragraph.`;

  const finalArticle = await runClaudeTextOnly(client, revisionSystemPrompt, revisionUserPrompt);
  const finalWordCount = finalArticle.split(/\s+/).filter(Boolean).length;
  console.log(`  Final article complete (~${finalWordCount} words).`);

  // ── Send email ─────────────────────────────────────────────────────────────
  console.log(`  Sending article email to ${process.env.RECIPIENT_EMAIL}...`);
  await sendArticleEmail(article.headline, finalArticle, editorialNotes);

  // ── Remove from pending store ──────────────────────────────────────────────
  const updated = loadPendingArticles();
  delete updated[uuid];
  savePendingArticles(updated);

  console.log(`[${new Date().toISOString()}] ── Article pipeline complete ──\n`);
}

// ─── Accept & Write server ────────────────────────────────────────────────────

function startAcceptServer() {
  const app = express();

  app.get('/accept/:uuid', (req, res) => {
    const { uuid } = req.params;

    const pending = loadPendingArticles();
    if (!pending[uuid]) {
      return res.status(404).send(
        '<html><body style="font-family:Arial;padding:20px;text-align:center;">' +
        '<p style="color:#666;">Article not found or already processed.</p>' +
        '<script>setTimeout(function(){window.close();},2000);</script>' +
        '</body></html>'
      );
    }

    // Respond immediately with a minimal page that auto-closes
    res.status(200).send(
      '<html><head><title>Accepted</title></head>' +
      '<body style="font-family:Arial;padding:40px;text-align:center;background:#f4f4f4;">' +
      '<p style="color:#00205b;font-size:16px;">Article accepted — check your inbox shortly.</p>' +
      '<script>setTimeout(function(){window.close();},1500);</script>' +
      '</body></html>'
    );

    // Process in background
    writeArticle(uuid).catch(err => {
      console.error(`[${new Date().toISOString()}] ERROR writing article ${uuid}: ${err.message}`);
    });
  });

  // ── Trigger endpoint: POST or GET /run-now?key=RUN_KEY ──────────────────────
  const RUN_KEY = process.env.RUN_KEY || '';

  app.get('/run-now', (req, res) => {
    if (RUN_KEY && req.query.key !== RUN_KEY) {
      return res.status(401).send('Unauthorized');
    }
    res.send('News scout triggered. Digest will be emailed shortly.');
    runNewsScout().catch(err => {
      console.error(`[${new Date().toISOString()}] ERROR in triggered run: ${err.message}`);
    });
  });

  app.listen(ACCEPT_SERVER_PORT, () => {
    console.log(`Accept server listening on http://localhost:${ACCEPT_SERVER_PORT}`);
  });
}

// ─── Main scout run ───────────────────────────────────────────────────────────

async function runNewsScout() {
  const startTime = Date.now();
  console.log(`\n[${new Date().toISOString()}] ── Traveltalk News Scout starting ──`);

  const required = ['ANTHROPIC_API_KEY', 'GMAIL_USER', 'GMAIL_APP_PASSWORD', 'RECIPIENT_EMAIL'];
  const missing = required.filter(k => !process.env[k]);
  if (missing.length > 0) {
    throw new Error(`Missing required environment variables: ${missing.join(', ')}\nCopy .env.example to .env and fill in your credentials.`);
  }

  const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
  const systemPrompt = loadSystemPrompt();

  const dateString = new Date().toLocaleDateString('en-AU', {
    weekday: 'long', year: 'numeric', month: 'long', day: 'numeric',
    timeZone: 'Australia/Sydney',
  });

  const cutoffDate = new Date();
  cutoffDate.setDate(cutoffDate.getDate() - 3);
  const cutoffString = cutoffDate.toLocaleDateString('en-AU', {
    year: 'numeric', month: 'long', day: 'numeric',
    timeZone: 'Australia/Sydney',
  });

  const userPrompt =
    `Today is ${dateString} (Sydney time). Your strict date cutoff is ${cutoffString} — do not include any story published before this date. ` +
    `Before including any story, verify its publication date from the source page. Discard anything older than 3 days or with no visible publication date. ` +
    `Search the internet for travel industry news published between ${cutoffString} and today, and generate 8 to 10 article ideas for Traveltalk magazine. ` +
    `Run multiple web searches across different categories — destination news, cruise, airline, industry news, trends, people, and quirky travel stories. ` +
    `Include the current month and year in your search queries to ensure fresh results. ` +
    `Focus on stories with genuine relevance to Australian travel agents and the Asia Pacific region. ` +
    `Format your output exactly as specified in your instructions, including the PUBLISHED date for each story.`;

  const rawDigest = await runWebSearchAgent(client, systemPrompt, userPrompt);

  if (!rawDigest) {
    throw new Error('Claude returned an empty response. Check your API key and try again.');
  }

  // Date filter — remove anything outside the 3-day window
  const dateFilteredDigest = filterArticlesByDate(rawDigest);

  // Deduplication
  const sentStories = loadSentStories();
  const sentUrls = new Set(sentStories.map(s => s.url));
  const cleanedDigest = filterDuplicateIdeas(dateFilteredDigest, sentUrls);

  // Parse and save pending articles (for accept buttons)
  const articleObjects = parseDigestBlocks(cleanedDigest);
  const pending = loadPendingArticles();
  for (const article of articleObjects) {
    pending[article.uuid] = article;
  }
  savePendingArticles(pending);
  console.log(`  Saved ${articleObjects.length} article idea(s) to pending store.`);

  // Save new URLs to dedup store
  const newUrls = extractUrls(rawDigest).filter(url => !sentUrls.has(url));
  const now = Date.now();
  const updatedStories = [
    ...sentStories,
    ...newUrls.map(url => ({ url, timestamp: now })),
  ];
  saveSentStories(updatedStories);
  console.log(`  Saved ${newUrls.length} new URL(s) to deduplication store.`);

  // Send digest email with accept buttons
  console.log(`  Sending digest to ${process.env.RECIPIENT_EMAIL}...`);
  await sendDigestEmail(cleanedDigest, dateString, articleObjects);

  const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
  console.log(`[${new Date().toISOString()}] ── Done in ${elapsed}s ──\n`);
}

// ─── Scheduler ────────────────────────────────────────────────────────────────

cron.schedule('0 7 * * *', () => {
  runNewsScout().catch(err => {
    console.error(`[${new Date().toISOString()}] ERROR:`, err.message);
  });
}, {
  timezone: 'Australia/Sydney',
});

// ─── Start HTTP accept server ─────────────────────────────────────────────────

startAcceptServer();

console.log('Traveltalk News Scout Agent running.');
console.log('Scheduled: 7:00am daily (Australia/Sydney)');
console.log(`Accept server: http://localhost:${ACCEPT_SERVER_PORT}/accept/[uuid]`);
console.log('To send a digest right now, run: node index.js --now\n');

// Allow immediate manual trigger via --now flag
if (process.argv.includes('--now')) {
  runNewsScout().catch(err => {
    console.error('Fatal error:', err.message);
    process.exit(1);
  });
}
