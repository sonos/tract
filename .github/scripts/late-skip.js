// `/ci skip-bench LEGS`: a late skip of the PR bench legs already scheduled when the
// comment is posted, for when the bench boxes are congested. Shared by ci-command.yml,
// which checks and acknowledges the command, and the cli.yml bench jobs, which look for
// it when a runner picks them up and then skip instead of benching.
//
// A LEG is a bench target (`i9-11900kb_rtx-4060_cuda`, `cortex-a53`), a box (every leg
// of it: `i9-11900kb_rtx-4060` is its cpu, cuda and wgpu legs), or one of the aliases.
// A comment applies to the runs created before it, so a later push or `/ci bench` benches
// everything again. Only the comments of users with write access count, whoever else
// types the command.

const COMMAND = /^\/ci\s+skip-bench\b(.*)$/i;

const ALIASES = {
  all: () => true,
  gpu: leg => /_(cuda|wgpu)$/.test(leg.target),
  cuda: leg => leg.target.endsWith('_cuda'),
  wgpu: leg => leg.target.endsWith('_wgpu'),
};

// The legs a comment names, lowercased, or null when it is not a skip-bench command.
function legsOf(body) {
  const m = COMMAND.exec((body || '').split('\n')[0].trim());
  if (!m) return null;
  return m[1].split(/[\s,]+/).map(s => s.toLowerCase()).filter(Boolean);
}

function matches(name, leg) {
  const alias = ALIASES[name];
  return alias ? alias(leg) : name === leg.target || name === leg.box;
}

// The names of `names` that are neither an alias nor in `known` (bench targets and boxes).
function unknown(names, known) {
  return names.filter(n => !Object.hasOwn(ALIASES, n) && !known.includes(n));
}

// The bench targets, boxes and dinghy devices cli.yml declares.
function knownLegs(cliYml) {
  return [...new Set([...cliYml.matchAll(/"(?:target|box|device)":\s*"([^"]+)"/g)].map(m => m[1].toLowerCase()))].filter(n => /^[a-z0-9][a-z0-9_.-]*$/.test(n));
}

// The skip-bench comment on PR `pr` that names `leg` ({ target, box }), posted after
// `since` by a user with write access, or null.
async function find(github, context, { pr, since, leg }) {
  const { owner, repo } = context.repo;
  const comments = await github.paginate(github.rest.issues.listComments, {
    owner, repo, issue_number: pr, since, per_page: 100,
  });
  const writers = new Map();
  for (const c of comments) {
    if (c.created_at < since) continue;
    const names = legsOf(c.body);
    if (!names || !names.some(n => matches(n, leg))) continue;
    const login = c.user.login;
    if (!writers.has(login)) {
      const { data } = await github.rest.repos.getCollaboratorPermissionLevel({ owner, repo, username: login });
      writers.set(login, ['admin', 'write'].includes(data.permission));
    }
    if (writers.get(login)) return { by: login, url: c.html_url };
  }
  return null;
}

module.exports = { legsOf, matches, unknown, knownLegs, find };
