import { DirectorClient } from '../client/director-client';
import { isHttpError } from '../client/http-client';
import type { DirectorOrgEvent } from '../models/director';

const originalFetch = global.fetch;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

function streamResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      chunks.forEach((chunk) => controller.enqueue(encoder.encode(chunk)));
      controller.close();
    },
  });
  return new Response(body, { headers: { 'content-type': 'text/event-stream' } });
}

function mockFetch(response: () => Response) {
  const mock = vi.fn().mockImplementation(() => Promise.resolve(response()));
  global.fetch = mock as typeof fetch;
  return mock;
}

async function collect(stream: AsyncGenerator<DirectorOrgEvent>): Promise<DirectorOrgEvent[]> {
  const events: DirectorOrgEvent[] = [];
  for await (const event of stream) events.push(event);
  return events;
}

describe('DirectorClient', () => {
  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('reads whether there is an org and starts one', async () => {
    const summary = {
      root_id: null,
      node_count: 0,
      repo_path: '/repo',
      directory: '',
      is_git_repository: true,
      boundary_enforcement: 'sandbox',
    };
    const fetchMock = mockFetch(() => jsonResponse(summary));
    const client = new DirectorClient({ host: 'http://example.com' });
    const conversation = { workspace: { working_dir: '/repo' }, agent_profile_id: 'default' };

    const before = await client.getOrg();
    await client.createOrg({ title: 'Checkout', task: 'Build the checkout flow', conversation });

    const calls = fetchMock.mock.calls;
    expect(before).toEqual(summary);
    expect(calls.map(([url, init]) => `${init.method} ${url}`)).toEqual([
      'GET http://example.com/api/director/org',
      'POST http://example.com/api/director/org',
    ]);
    expect(JSON.parse(calls[1][1].body)).toEqual({
      title: 'Checkout',
      task: 'Build the checkout flow',
      conversation,
    });
  });

  it('sends a message to the org from a directory', async () => {
    const routed = {
      node_id: 'payments.api',
      team: 'API',
      conversation_id: 'c-1',
      started_org: false,
      chosen_by: 'model',
      reason: 'It is about refunds.',
    };
    const fetchMock = mockFetch(() => jsonResponse(routed));
    const client = new DirectorClient({ host: 'http://example.com' });

    const result = await client.routeMessage({
      text: 'Add refunds',
      path: 'services/api',
      auto: true,
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(`${init.method} ${url}`).toBe('POST http://example.com/api/director/org/messages');
    expect(JSON.parse(init.body)).toEqual({
      text: 'Add refunds',
      path: 'services/api',
      auto: true,
    });
    expect(result).toEqual(routed);

    await client.routeMessage({ text: 'And partial ones', session_id: 's1a2b3c' });
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({
      text: 'And partial ones',
      session_id: 's1a2b3c',
    });
  });

  it('opens a session for an event', async () => {
    const opened = {
      session_id: 's1a2b3c',
      node_id: 'services.api@s1a2b3c',
      team: 'API',
      conversation_id: 'c-1',
      duplicate: false,
      chosen_by: 'model',
      reason: 'It is about orders.',
    };
    const fetchMock = mockFetch(() => jsonResponse(opened));
    const client = new DirectorClient({ host: 'http://example.com' });
    const event = {
      text: 'Orders are slow',
      payload: { issue: { key: 'SHOP-7' } },
      source: { name: 'Jira', event_key: 'SHOP-7' },
    };

    const result = await client.openSessionForEvent(event);

    const [url, init] = fetchMock.mock.calls[0];
    expect(`${init.method} ${url}`).toBe('POST http://example.com/api/director/org/events');
    expect(JSON.parse(init.body)).toEqual(event);
    expect(result).toEqual(opened);
  });

  it('gets the automation that opens sessions for events', async () => {
    const bundle = {
      name: 'Open a session of the org',
      entrypoint: 'python3 main.py',
      tarball_base64: 'H4sI',
    };
    const fetchMock = mockFetch(() => jsonResponse(bundle));
    const client = new DirectorClient({ host: 'http://example.com' });

    const result = await client.getOpenSessionAutomation({ key: '{issue.key}', source: 'Jira' });

    const [url, init] = fetchMock.mock.calls[0];
    expect(`${init.method} ${url}`).toBe(
      'GET http://example.com/api/director/automations/open-session?key=%7Bissue.key%7D&source=Jira'
    );
    expect(result).toEqual(bundle);
  });

  it('opens a session at a team, lists the open ones and closes one', async () => {
    const session = {
      id: 's1a2b3c',
      title: 'Refunds',
      team_id: 'payments.api',
      team: 'API',
      above_id: 'payments',
      request: 'Add refunds',
      opened_at: '2026-11-15T00:00:00+00:00',
      status: 'idle',
      review: null,
      conversation_id: 'c-9',
      teams: [],
    };
    const opened = { session, conversation_id: 'c-9', chosen_by: 'path', reason: '' };
    const fetchMock = mockFetch(() => jsonResponse(opened));
    const client = new DirectorClient({ host: 'http://example.com' });

    const result = await client.openSession({
      text: 'Add refunds',
      title: 'Refunds',
      node_id: 'payments.api',
    });
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse([session])));
    const listed = await client.listSessions();
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse(null, 202)));
    await client.closeSession('s1a2b3c');
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse(session)));
    const one = await client.getSession('s1a2b3c');
    await client.answerSessionEscalation('s1a2b3c', 'payments.api', 'jwt/1', 'Opaque.');
    const place = { conversation_id: 'c-9', node_id: 'payments.api', links: [] };
    fetchMock.mockImplementation(() => Promise.resolve(jsonResponse(place)));
    const found = await client.getConversationPlace('c-9');
    await client.joinConversation('c-9');

    const calls = fetchMock.mock.calls;
    expect(calls.map(([url, init]) => `${init.method} ${url}`)).toEqual([
      'POST http://example.com/api/director/org/sessions',
      'GET http://example.com/api/director/org/sessions',
      'DELETE http://example.com/api/director/org/sessions/s1a2b3c',
      'GET http://example.com/api/director/org/sessions/s1a2b3c',
      'POST http://example.com/api/director/org/sessions/s1a2b3c/teams/payments.api/escalations/jwt%2F1/answer',
      'GET http://example.com/api/director/org/conversations/c-9',
      'POST http://example.com/api/director/org/conversations/c-9/joined',
    ]);
    expect(JSON.parse(calls[4][1].body)).toEqual({ answer: 'Opaque.' });
    expect(one).toEqual(session);
    expect(found).toEqual(place);
    expect(JSON.parse(calls[0][1].body)).toEqual({
      text: 'Add refunds',
      title: 'Refunds',
      node_id: 'payments.api',
    });
    expect(result).toEqual(opened);
    expect(listed).toEqual([session]);
  });

  it('reads the history of the org, and what came before a time', async () => {
    const history = { events: [], earlier: false };
    const fetchMock = mockFetch(() => jsonResponse(history));
    const client = new DirectorClient({ host: 'http://example.com' });

    const latest = await client.getOrgHistory();
    await client.getOrgHistory(20, '2026-11-01T10:00:00+00:00');

    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      'http://example.com/api/director/org/history?limit=100',
      'http://example.com/api/director/org/history?limit=20&before=2026-11-01T10%3A00%3A00%2B00%3A00',
    ]);
    expect(latest).toEqual(history);
  });

  it('reports a refused answer as an HTTP error', async () => {
    mockFetch(() => jsonResponse({ detail: 'still with team root' }, 409));
    const client = new DirectorClient({ host: 'http://example.com' });

    const refusal = await client
      .answerSessionEscalation('s1', 'api', 'jwt', 'x')
      .catch((error) => error);

    expect(isHttpError(refusal) && refusal.status).toBe(409);
  });

  it('calls the node routes with the node id escaped and the session key', async () => {
    const fetchMock = mockFetch(() => jsonResponse({ documents: [], reports: [] }));
    const client = new DirectorClient({ host: 'http://example.com/', apiKey: 'secret' });

    await client.getNode('payments/api');
    const memory = await client.getNodeMemory('payments.api');
    await client.getNodeOwnership('payments.api');

    const calls = fetchMock.mock.calls;
    expect(calls.map(([url, init]) => `${init.method} ${url}`)).toEqual([
      'GET http://example.com/api/director/org/nodes/payments%2Fapi',
      'GET http://example.com/api/director/org/nodes/payments.api/memory',
      'GET http://example.com/api/director/org/nodes/payments.api/ownership',
    ]);
    expect(calls[0][1].headers['X-Session-API-Key']).toBe('secret');
    expect(memory).toEqual({ documents: [], reports: [] });
  });

  it('reads the threads of a node', async () => {
    const thread = {
      ends: [
        { node_id: 'root', member: 'manager' },
        { node_id: 'payments.api', member: 'ic' },
      ],
      messages: [{ at: '2026-11-01T00:00:00+00:00', sender: 'manager', text: 'Status?' }],
    };
    const fetchMock = mockFetch(() => jsonResponse([thread]));
    const client = new DirectorClient({ host: 'http://example.com' });

    const threads = await client.getNodeMessages('payments.api');

    expect(fetchMock.mock.calls[0][0]).toBe(
      'http://example.com/api/director/org/nodes/payments.api/messages'
    );
    expect(threads).toEqual([thread]);
  });

  it("lists a team's changes, shows a file and writes one by hand", async () => {
    const fetchMock = mockFetch(() => jsonResponse({ path: 'api/a.py', commit: 'abc' }));
    const client = new DirectorClient({ host: 'http://example.com' });

    await client.getNodeChanges('services.api');
    await client.getNodeChangedFile('services.api', 'api/a b.py');
    await client.getAcceptedChanges('abc1234', 'def5678', 'api');
    await client.getAcceptedFile('abc1234', 'def5678', 'api/a.py');
    const edit = await client.editNodeFile('services.api', 'api/a.py', 'x\n');

    const calls = fetchMock.mock.calls.map(
      ([url, init]) => `${init.method} ${url} ${init.body ?? ''}`
    );
    expect(calls).toEqual([
      'GET http://example.com/api/director/org/nodes/services.api/changes ',
      'GET http://example.com/api/director/org/nodes/services.api/changes/file?path=api%2Fa+b.py ',
      'GET http://example.com/api/director/org/accepted/changes?base=abc1234&head=def5678&path=api ',
      'GET http://example.com/api/director/org/accepted/changes/file?base=abc1234&head=def5678&path=api%2Fa.py ',
      'PUT http://example.com/api/director/org/nodes/services.api/files?path=api%2Fa.py {"content":"x\\n"}',
    ]);
    expect(edit).toEqual({ path: 'api/a.py', commit: 'abc' });
  });

  it('reads and changes the limits on new teams, and searches teams', async () => {
    const state = {
      max_teams: 32,
      max_depth: 8,
      allowed_profiles: ['codex'],
      teams: 3,
      depth: 2,
      max_concurrent_runs: 10,
    };
    const fetchMock = mockFetch(() => jsonResponse(state));
    const client = new DirectorClient({ host: 'http://example.com' });

    const read = await client.getSettings();
    await client.updateSettings({ max_depth: 4 });
    await client.searchTeams('api web', 5);

    const calls = fetchMock.mock.calls;
    expect(calls.map(([url, init]) => `${init.method} ${url}`)).toEqual([
      'GET http://example.com/api/director/settings',
      'PATCH http://example.com/api/director/settings',
      'GET http://example.com/api/director/org/search?q=api+web&limit=5',
    ]);
    expect(JSON.parse(calls[1][1].body)).toEqual({ max_depth: 4 });
    expect(read).toEqual(state);
  });

  it('pauses and resumes the org, and reads what resuming does', async () => {
    const recovery = {
      paused: 'crash',
      items: [{ node_id: 'api', title: 'API', kind: 'run_again', detail: 'Its IC runs again.' }],
      messages_held: 2,
    };
    const fetchMock = mockFetch(() => jsonResponse(recovery));
    const client = new DirectorClient({ host: 'http://example.com' });

    await client.pauseOrg();
    const read = await client.getRecovery();
    await client.resumeOrg();

    expect(fetchMock.mock.calls.map(([url, init]) => `${init.method} ${url}`)).toEqual([
      'POST http://example.com/api/director/org/pause',
      'GET http://example.com/api/director/org/recovery',
      'POST http://example.com/api/director/org/resume',
    ]);
    expect(read).toEqual(recovery);
  });

  it('pulls and pushes the org and settles a merge', async () => {
    const sync = {
      remote: 'origin',
      result: 'conflicts',
      head: 'abc',
      merge: { remote: 'origin', theirs: 'def', conflicts: [] },
      memory: null,
    };
    const fetchMock = mockFetch(() => jsonResponse(sync));
    const client = new DirectorClient({ host: 'http://example.com' });

    const pulled = await client.pullOrg();
    await client.getMerge();
    await client.resolveMerge({ choices: { 'field:api:headline': 'theirs' }, rest: 'mine' });
    await client.abortMerge();
    await client.pushOrg('upstream');
    await client.startAgain('s1a2b3c', 'services.api');
    await client.startAgain('s1a2b3c', 'services.api', { workspace: { working_dir: '/r' } });

    const calls = fetchMock.mock.calls.map(
      ([url, init]) => `${init.method} ${url} ${init.body ?? ''}`
    );
    expect(calls).toEqual([
      'POST http://example.com/api/director/org/pull {"remote":"origin"}',
      'GET http://example.com/api/director/org/merge ',
      'POST http://example.com/api/director/org/merge/resolve {"choices":{"field:api:headline":"theirs"},"rest":"mine"}',
      'POST http://example.com/api/director/org/merge/abort ',
      'POST http://example.com/api/director/org/push {"remote":"upstream"}',
      'POST http://example.com/api/director/org/sessions/s1a2b3c/teams/services.api/start-again {}',
      'POST http://example.com/api/director/org/sessions/s1a2b3c/teams/services.api/start-again {"conversation":{"workspace":{"working_dir":"/r"}}}',
    ]);
    expect(pulled).toEqual(sync);
  });

  it('streams events, across chunk boundaries and past keep-alives', async () => {
    const snapshot = { type: 'snapshot', focus_id: 'root', nodes: [], escalations: [] };
    const removed = { type: 'node_removed', id: 'a' };
    const wire =
      `event: snapshot\ndata: ${JSON.stringify(snapshot)}\n\n` +
      ': keep-alive\n\n' +
      `event: node_removed\r\ndata: ${JSON.stringify(removed)}\r\n\r\n`;
    const middle = Math.floor(wire.length / 2);
    mockFetch(() =>
      streamResponse([wire.slice(0, 20), wire.slice(20, middle), wire.slice(middle)])
    );
    const client = new DirectorClient({ host: 'http://example.com' });

    const events = await collect(client.streamOrgTree());

    expect(events).toEqual([snapshot, removed]);
  });

  it('asks for the focused node and every expanded node', async () => {
    const fetchMock = mockFetch(() => streamResponse([]));
    const client = new DirectorClient({ host: 'http://example.com', apiKey: 'secret' });
    const controller = new AbortController();

    await collect(
      client.streamOrgTree({
        node: 'payments',
        expanded: ['payments.api', 'a b'],
        signal: controller.signal,
      })
    );
    await collect(new DirectorClient({ host: 'http://example.com' }).streamOrgTree({ full: true }));

    const [[url, init], [rootUrl, rootInit]] = fetchMock.mock.calls;
    expect(url).toBe(
      'http://example.com/api/director/org/tree-stream?node=payments&expanded=payments.api&expanded=a+b'
    );
    expect(init.headers['X-Session-API-Key']).toBe('secret');
    expect(init.signal).toBe(controller.signal);
    expect(rootUrl).toBe('http://example.com/api/director/org/tree-stream?full=true');
    expect(rootInit.headers).not.toHaveProperty('X-Session-API-Key');
  });

  it('reports a refused stream as an HttpError with the server detail', async () => {
    mockFetch(() => jsonResponse({ detail: 'Unknown node: missing' }, 404));
    const client = new DirectorClient({ host: 'http://example.com' });

    const error = await collect(client.streamOrgTree({ node: 'missing' })).catch(
      (caught: unknown) => caught
    );

    expect(isHttpError(error)).toBe(true);
    expect(error).toMatchObject({ status: 404, detail: 'Unknown node: missing' });
  });
});
