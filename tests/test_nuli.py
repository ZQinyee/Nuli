import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, call, patch
from uuid import uuid4

from core.agent import Assistant, run_turn
from core.cli import Console, run_cli, show_preview
from core.codex_agent import CodexAgent, CodexResult
from core.jobs import Jobs
from core.memory import size
from core.models import ModelReply, codex_usage
from core.routing import routing_candidates
from core.storage import Store, save_json
from core.terminal import markdown_fragments
from core.tools import Workspace
from core.trace import Trace


def reply(content="", /, *, tool=None, **arguments):
    message = {"role": "assistant", "content": content}
    if tool:
        message["tool_calls"] = [{"function": {"name": tool, "arguments": arguments}}]
    return message


def routed(action, **fields):
    return reply(json.dumps({"action": action, **fields}, ensure_ascii=False))


class NuliTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.store = Store(self.root)
        self.workspace = Workspace(self.root)

    def traces(self):
        return [[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                for path in (self.root / ".ycode/runs").glob("*.jsonl")]

    async def test_codex_task_resumes_the_same_native_session_after_restart(self):
        async def router(messages, tools):
            self.assertFalse(tools)
            return routed("new", title="Edit")

        calls = []

        class Executor:
            async def run(self, prompt, trace, progress, *, thread_id, interrupted_turn, checkpoint):
                calls.append((prompt, thread_id, interrupted_turn))
                checkpoint("native-thread", "native-turn")
                return CodexResult("Native answer", "native-thread", ["changed.py"])

        review = AsyncMock()
        first = await Assistant(self.store, router, executor=Executor()).send("改代码", self.workspace, review=review)
        second = await Assistant(Store(self.root), self.unexpected_chat, executor=Executor()).send(
            "运行测试", self.workspace, review=review,
        )
        self.assertEqual(calls, [("改代码", None, None), ("运行测试", "native-thread", None)])
        self.assertEqual(review.await_args_list, [call("Native answer", "Edit", None)] * 2)
        self.assertEqual(first["task"]["id"], second["task"]["id"])
        self.assertEqual(second["task"]["codexThreadId"], "native-thread")
        self.assertEqual(second["task"]["artifacts"], ["changed.py"])

    async def test_codex_bridge_verifies_and_answers_a_native_approval(self):
        seen = []
        item = {"id": "cmd", "type": "commandExecution", "command": "git commit -m 'Finish task'",
                "cwd": str(self.root), "status": "inProgress"}

        class FakeRpc:
            events = []

            async def call(self, method, params):
                seen.append((method, params))
                if method == "thread/start":
                    return {"thread": {"id": "native-thread"}}
                self.events = [
                    {"method": "item/started", "params": {"item": item, "turnId": "native-turn"}},
                    {"id": 12, "method": "item/commandExecution/requestApproval",
                     "params": {"itemId": "cmd", "threadId": "native-thread", "turnId": "native-turn"}},
                    {"method": "item/completed", "params": {"item": {**item, "status": "completed"}}},
                    {"method": "item/completed", "params": {"item": {"id": "answer", "type": "agentMessage",
                                                                   "text": "Committed."}}},
                    {"method": "turn/completed", "params": {"turn": {"id": "native-turn", "status": "completed"}}},
                ]
                return {"turn": {"id": "native-turn"}}

            async def send(self, event):
                seen.append(event)

        @contextlib.asynccontextmanager
        async def connect(root):
            self.assertEqual(root, self.root)
            yield FakeRpc()

        async def approve(detail, diff):
            self.assertIn(item["command"], detail)
            self.assertIn(str(self.root), detail)
            self.assertEqual(diff, "")
            return True

        with patch("core.codex_agent.connect", connect), Trace(self.root).run("commit", "test") as trace:
            result = await CodexAgent(self.root, True, approve).run("commit", trace, lambda _: None)
        self.assertEqual(seen[0][1]["sandbox"], "workspace-write")
        self.assertEqual(seen[0][1]["approvalPolicy"], "on-request")
        self.assertEqual(seen[2], {"id": 12, "result": {"decision": "accept"}})
        self.assertEqual(result.answer, "Committed.")

    async def test_codex_recovery_returns_completed_native_turn_without_replaying(self):
        seen = []

        class FakeRpc:
            async def call(self, method, params):
                seen.append(method)
                return {"thread": {"id": "native-thread", "turns": [{
                    "id": "native-turn", "status": "completed",
                    "items": [{"type": "agentMessage", "text": "The command already finished."}],
                }]}}

        @contextlib.asynccontextmanager
        async def connect(root):
            yield FakeRpc()

        with patch("core.codex_agent.connect", connect), Trace(self.root).run("continue", "test") as trace:
            result = await CodexAgent(self.root, False).run(
                "continue", trace, lambda _: None, thread_id="native-thread", interrupted_turn="native-turn",
            )
        self.assertEqual(seen, ["thread/resume"])
        self.assertEqual(result.answer, "The command already finished.")

    async def test_console_push_resumes_the_current_codex_session(self):
        task = {"id": str(uuid4()), "title": "Edit", "goal": "Edit the project", "updatedAt": 1,
                "artifacts": [], "history": [], "codexThreadId": "native-thread"}
        self.store.save_task(task)
        console = Console(self.root, self.unexpected_chat, True)
        result = CodexResult("Ready to push", "native-thread", [])
        with patch.object(console.assistant.executor, "run", return_value=result) as run:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                await console.run(console.entry("/push"))
                await console.run(console.entry("push 吧"))
        self.assertEqual([args.args[0] for args in run.await_args_list], ["push", "push 吧"])
        self.assertTrue(all(args.kwargs["thread_id"] == "native-thread" for args in run.await_args_list))
        self.assertEqual(output.getvalue(), "[Edit] Ready to push\n" * 2)

    async def test_push_and_its_login_followups_stay_in_the_review_task(self):
        review_request = "你看看仓库代码哪里还能优化"
        blocker = "推送失败，需要先登录 GitHub CLI。"
        travel = {"id": str(uuid4()), "title": "北海道札幌行程", "goal": "安排札幌旅行", "updatedAt": 1,
                  "artifacts": [], "history": [], "codexThreadId": "travel-thread"}
        novel = {**travel, "id": str(uuid4()), "title": "写一篇小说", "goal": "写一篇言情小说",
                 "codexThreadId": "novel-thread"}
        for task in (travel, novel):
            self.store.save_task(task)

        async def router(messages, tools):
            payload = json.loads(messages[-1]["content"])
            request = payload["input"]
            if request == review_request:
                return routed("new", title="代码审查")
            active = payload["active_task"]
            self.assertIn(active["id"], {card["id"] for card in payload["tasks"]})
            if request == "札幌冬天好玩吗":
                return routed("resume", id=travel["id"])
            if request == "我的小说写得怎么样啊":
                self.assertEqual(active["id"], travel["id"])
                return routed("resume", id=novel["id"])
            self.assertEqual(active["id"], review["task"]["id"])
            self.assertLessEqual(len(active["recent"]), 4)
            self.assertTrue(any("GitHub CLI" in item["content"] for item in active["recent"]))
            return routed("resume", id=active["id"])

        async def execute(prompt, trace, progress, *, thread_id, interrupted_turn, checkpoint):
            native = thread_id or ("review-thread" if prompt == review_request else "parallel-thread")
            checkpoint(native, "native-turn")
            answer = "先用 GitHub CLI 完成设备认证。" if prompt == "怎么登录" else blocker
            return CodexResult(answer, native, [])

        executor = CodexAgent(self.root, False)
        assistant = Assistant(self.store, router, executor=executor)
        with patch.object(executor, "run", side_effect=execute) as run:
            review = await assistant.send(review_request)
            await assistant.send("改第一点")
            await assistant.send(self.store.enqueue("写一首短诗", new_task=True))
            followups = ("push", "别问我yesorno了，都选yes", "好了没", "怎么登录", "github",
                         "我在网页版已经登陆了啊", "推送代码啊", "我问的就是怎么完成github登陆了")
            for request in followups:
                response = await assistant.send(request)
                self.assertEqual(response["task"]["id"], review["task"]["id"])
            main_task = self.store.load_task(review["task"]["id"])
            self.assertEqual([message["content"] for message in main_task["history"] if message["role"] == "user"],
                             [review_request, "改第一点", *followups])
            self.assertEqual([call.kwargs["thread_id"] for call in run.await_args_list[-len(followups):]],
                             ["review-thread"] * len(followups))
            self.assertEqual((await assistant.send("札幌冬天好玩吗"))["task"]["id"], travel["id"])
            self.assertEqual((await assistant.send("我的小说写得怎么样啊"))["task"]["id"], novel["id"])
        self.assertEqual(len(self.store.task_cards()), 4)

    def long_task(self):
        history = []
        for index in range(9):
            history.extend(({"role": "user", "content": f"Turn {index}: " + "a" * 720}, reply(f"Done {index}")))
        task = {"id": str(uuid4()), "title": "Report", "goal": "Prepare a report", "history": history,
                "artifacts": [], "updatedAt": 1}
        self.store.save_task(task)
        return task

    async def test_long_history_is_bounded_without_changing_the_archive(self):
        task = self.long_task()
        task["history"][-1:-1] = [
            reply(tool="read_file", path="report.md"),
            {"role": "tool", "tool_name": "read_file", "content": "页" * 2000},
        ]
        history = task["history"]

        async def chat(messages, tools):
            self.assertLessEqual(size(messages), 4096)
            self.assertIn("Facts from early turns", messages[1]["content"])
            self.assertNotIn(history[0], messages)
            result_index = next(i for i, item in enumerate(messages) if item["role"] == "tool")
            self.assertIn("tool_calls", messages[result_index - 1])
            self.assertIn("[omitted]", messages[result_index]["content"])
            self.assertEqual(messages[-1]["content"], "Follow up")
            return reply("Done")

        original = list(history)
        answer, messages = await run_turn("Follow up", chat, self.workspace, history,
                                          summary={"through": 4, "text": "Facts from early turns"}, context_bytes=4096)
        self.assertEqual(answer, "Done")
        self.assertEqual(messages, [{"role": "user", "content": "Follow up"}, reply("Done")])
        self.assertEqual(history, original)
        self.assertEqual(history[-2]["content"], "页" * 2000)

    async def test_summary_merges_with_new_turns_and_advances_incrementally(self):
        task = self.long_task()
        started, finish = asyncio.Event(), asyncio.Event()
        batches = []

        async def chat(messages, tools):
            if tools:
                return reply("Latest answer")
            batches.append(messages[-1]["content"])
            started.set()
            await finish.wait()
            return reply("Facts from early turns")

        assistant = Assistant(self.store, chat, context_bytes=4096)
        worker = asyncio.create_task(assistant.summarize(task["id"]))
        try:
            await asyncio.wait_for(started.wait(), 2)
            with self.assertRaisesRegex(RuntimeError, "busy"):
                await Assistant(Store(self.root), chat, context_bytes=4096).summarize(task["id"])
            await assistant.send("继续 [Report]：new message", self.workspace)
        finally:
            finish.set()
            await worker
        stored = self.store.load_task(task["id"])
        self.assertEqual(stored["history"][:-2], task["history"])
        self.assertEqual(stored["history"][-1]["content"], "Latest answer")
        through = stored["memory"]["through"]
        self.assertGreater(through, 0)
        self.assertEqual(stored["history"][through]["role"], "user")
        self.assertIn("Turn 0:", batches[0])
        await assistant.summarize(task["id"])
        self.assertNotIn("Turn 0:", batches[1])
        self.assertIn("Facts from early turns", batches[1])
        self.assertGreater(self.store.load_task(task["id"])["memory"]["through"], through)

    async def test_save_failure_resumes_finished_answer_without_model(self):
        async def chat(messages, tools):
            return routed("new", title="Report", answer="Ready")

        with patch.object(self.store, "save_task", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                await Assistant(self.store, chat).send("Report", self.workspace)
        review = AsyncMock()
        with patch.object(self.store, "task_cards", side_effect=AssertionError("task lookup")):
            result = await Assistant(self.store, self.unexpected_chat).send(None, self.workspace, review=review)
        review.assert_awaited_once_with("Ready", "Report", None)
        self.assertEqual(result["answer"], "Ready")
        self.assertEqual(len(result["task"]["history"]), 2)
        self.assertIsNone(self.store.resume())

    async def unexpected_chat(self, messages, tools):
        self.fail("A finished answer must be recovered without another model call")

    async def test_retry_after_journal_cleanup_failure_keeps_each_turn_once(self):
        async def chat(messages, tools):
            return routed("new", title="Report", answer="First") if not tools else reply("Second")

        assistant = Assistant(self.store, chat)
        with patch("core.storage.Turn.complete", side_effect=OSError("cleanup")):
            with self.assertRaisesRegex(OSError, "cleanup"):
                await assistant.send("start", self.workspace)
        await assistant.send("继续 [Report]：more", self.workspace)
        result = await Assistant(Store(self.root), self.unexpected_chat).send(None, self.workspace)
        self.assertEqual([m["content"] for m in result["task"]["history"]],
                         ["start", "First", "继续 [Report]：more", "Second"])
        self.assertIsNone(self.store.resume())

    async def test_edit_recovery_preserves_file_and_reports_outcome(self):
        async def chat(messages, tools):
            if messages[-1]["role"] == "user":
                return reply(tool="write_file", path=messages[-1]["content"], content="proposed")
            return reply("Prepared file")

        for failure in ("saving", "reviewing"):
            with self.subTest(failure=failure):
                filename = failure + ".txt"
                entry = self.store.enqueue(filename, new_task=True)

                async def approve(answer, title, edit):
                    edit.apply()
                    if failure == "reviewing":
                        raise OSError("interrupted")
                    return True

                with patch.object(self.store, "save_task", side_effect=OSError("interrupted")):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        await Assistant(self.store, chat).send(entry, Workspace(self.root, True), review=approve)
                path = self.root / filename
                self.assertEqual(path.read_text(), "proposed")
                path.write_text("later external edit")
                reopened = Assistant(Store(self.root), self.unexpected_chat)
                result = await reopened.send(None, Workspace(self.root, True))
                self.assertEqual(path.read_text(), "later external edit")
                if failure == "saving":
                    self.assertEqual(result["task"]["artifacts"], [filename])
                else:
                    self.assertIn(filename, result["notice"])
                    self.assertEqual(result["task"]["artifacts"], [])
                self.assertIsNone(self.store.resume())

    async def test_concurrent_followups_keep_conflict_for_resume(self):
        self.store.save_task({"id": str(uuid4()), "title": "Report", "goal": "Report", "updatedAt": 1,
                              "artifacts": [], "history": []})
        started, release = asyncio.Event(), asyncio.Event()
        seen = []

        async def chat(messages, tools):
            seen.append([m["content"] for m in messages[1:]])
            if len(seen) == 1:
                started.set()
                await release.wait()
            return reply("OK")

        first = Assistant(self.store, chat)
        other = Assistant(Store(self.root), chat)
        a, b = "继续 [Report]：first", "继续 [Report]：second"
        slow = asyncio.create_task(first.send(a, self.workspace))
        await asyncio.wait_for(started.wait(), 2)
        try:
            await other.send(b, self.workspace)
        finally:
            release.set()
        with self.assertRaisesRegex(RuntimeError, "/resume"):
            await slow
        result = await first.send(None, self.workspace)
        self.assertEqual([m["content"] for m in result["task"]["history"]], [b, "OK", a, "OK"])
        self.assertEqual(seen[-1], [b, "OK", a])

    async def test_direct_answer_and_known_task_reuse_history(self):
        async def chat(messages, tools):
            if not tools:
                self.assertEqual(json.loads(messages[-1]["content"])["input"], "你好")
                return routed("new", title="周报", answer="发布进度周报")
            self.assertEqual([message["content"] for message in messages[1:]],
                             ["你好", "发布进度周报", "继续 [周报]：更新标题"])
            return reply("本周进度")

        review = AsyncMock()
        first = await Assistant(self.store, chat).send("你好", self.workspace, review=review)
        second = await Assistant(Store(self.root), chat).send("继续 [周报]：更新标题", self.workspace, review=review)
        self.assertEqual(review.await_args_list, [call("发布进度周报", "周报", None), call("本周进度", "周报", None)])
        self.assertEqual(second["task"]["id"], first["task"]["id"])
        self.assertEqual(second["answer"], "本周进度")
        traces = {events[0]["request"]: events for events in self.traces()}
        self.assertEqual([event["phase"] for event in traces["你好"] if event["event"] == "model.started"],
                         ["routing"])
        continued = traces["继续 [周报]：更新标题"]
        self.assertEqual([event["phase"] for event in continued if event["event"] == "model.started"],
                         ["answering"])
        self.assertEqual(continued[-1]["task_id"], first["task"]["id"])

    def test_task_index_tracks_updates_and_rebuilds_from_task_files(self):
        task = {"id": str(uuid4()), "title": "Report", "goal": "Write a report", "updatedAt": 1,
                "artifacts": [], "history": [reply("Full report")]}
        path = self.store.task_path(task["id"])
        save_json(path, task)
        card, = self.store.task_cards()
        self.assertNotIn("history", card)

        writer = Store(self.root)
        writer.save_task({**task, "memory": {"through": 1, "text": "Report draft"}, "updatedAt": 2})
        with patch.object(self.store, "_iter_tasks", side_effect=AssertionError("full scan")):
            updated, = self.store.task_cards()
        self.assertEqual((updated["summary"], updated["updatedAt"]), ("Report draft", 2))

        # A task was written just before an interrupted process could update the cache.
        save_json(path, {**task, "title": "Updated report"})
        self.assertEqual(self.store.task_cards()[0]["title"], "Updated report")
        self.store.index_path.write_text("invalid JSON", encoding="utf-8")
        self.assertEqual(self.store.task_cards()[0]["title"], "Updated report")
        self.assertEqual(writer.load_task(task["id"])["history"], task["history"])

    def test_legacy_task_index_rebuilds_history_keywords_and_tracks_changes(self):
        task = {"id": str(uuid4()), "title": "Report", "goal": "Write a report", "updatedAt": 1,
                "artifacts": [], "history": [reply("The parser is ready.")]}
        self.store.save_task(task)
        cards = {card["id"]: card for card in self.store.task_cards()}
        cards[task["id"]].pop("historyKeywords")
        save_json(self.store.index_path, {"revision": self.store.tasks.stat().st_mtime_ns, "cards": cards})

        reader = Store(self.root)
        self.assertIn("parser", reader.task_cards()[0]["historyKeywords"])
        writer = Store(self.root)
        with patch.object(reader, "_iter_tasks", side_effect=AssertionError("unnecessary rebuild")):
            self.assertIn("parser", reader.task_cards()[0]["historyKeywords"])
            writer.save_task({**task, "updatedAt": 2, "history": [reply("The router is ready.")]})
            keywords = reader.task_cards()[0]["historyKeywords"]
        self.assertIn("router", keywords)
        self.assertNotIn("parser", keywords)

    def test_history_index_only_loads_matching_tasks_after_restart(self):
        archived = {"id": str(uuid4()), "title": "旧记录", "goal": "Earlier work", "updatedAt": 0,
                    "artifacts": [], "history": [reply("The ROUTER is ready."),
                                                 {"role": "user", "content": "优化仓库代码"}]}
        self.store.save_task(archived)
        for index in range(40):
            self.store.save_task({"id": str(uuid4()), "title": f"Report {index}", "goal": "Write a report",
                                  "updatedAt": index + 1, "artifacts": [],
                                  "history": [reply("An unrelated response."),
                                              {"role": "tool", "content": "优化仓库代码 ROUTER"}]})
        self.store.task_cards()
        reader = Store(self.root)
        with patch.object(reader, "_iter_tasks", side_effect=AssertionError("full history scan")):
            cards = reader.task_cards()
            for request, evidence in (("继续优化仓库代码", "优化仓库代码"), ("continue route", "ROUTER"),
                                      ("continue he", "The")):
                with self.subTest(request=request), patch.object(reader, "load_task", wraps=reader.load_task) as load:
                    candidates = routing_candidates(reader, request, cards)
                    load.assert_called_once_with(archived["id"])
                    self.assertEqual(candidates[0]["id"], archived["id"])
                    self.assertIn(evidence, candidates[0]["match"])
                    self.assertLessEqual(len(candidates), 20)
                    self.assertIn(cards[0]["id"], [card["id"] for card in candidates])

    async def test_routes_older_tasks_by_metadata_summary_and_history(self):
        def task(title, updated, *, history=None, summary=None):
            record = {"id": str(uuid4()), "title": title, "goal": title, "updatedAt": updated,
                      "artifacts": [], "history": history or []}
            if summary:
                record["memory"] = {"through": 1, "text": summary}
            self.store.save_task(record)
            return record["id"]

        travel = task("北海道札幌行程", 0)
        summary = task("规划登山活动", 1, summary="约好下周去藻岩山。")
        novel = task("写一篇言情小说", 2, history=[reply("这篇小说的男主是陈渡。")])
        recent = [task(f"Report {index}", index) for index in range(3, 25)]
        self.store.task_cards()

        cases = [("札幌冬天适合去哪", travel, None), ("藻岩山后来怎么样了", summary, "藻岩山"),
                 ("陈渡后来怎么样了", novel, "陈渡")]
        for request, expected, keyword in cases:
            async def chat(messages, tools):
                if tools:
                    return reply("Resumed the task")
                payload = json.loads(messages[-1]["content"])
                self.assertLessEqual(len(payload["tasks"]), 20)
                self.assertEqual(payload["tasks"][0]["id"], expected)
                self.assertNotIn("historyKeywords", payload["tasks"][0])
                self.assertIn(recent[-1], [card["id"] for card in payload["tasks"]])
                if keyword:
                    self.assertIn(keyword, payload["tasks"][0]["match"])
                return routed("resume", id=expected)

            with patch.object(self.store, "load_task", wraps=self.store.load_task) as load:
                result = await Assistant(self.store, chat).send(request, self.workspace)
            self.assertEqual(result["task"]["id"], expected)
            loaded = {call.args[0] for call in load.call_args_list}
            self.assertEqual(loaded, {expected})

        async def clarify(messages, tools):
            return routed("clarify", question="你想接着聊哪项任务？")

        with patch.object(self.store, "load_task", side_effect=AssertionError("history lookup")):
            result = await Assistant(self.store, clarify).send("那个后来怎么样了", self.workspace)
        self.assertEqual(result, {"question": "你想接着聊哪项任务？"})

    async def test_interrupted_request_stays_bound_to_its_task(self):
        report_id = str(uuid4())
        self.store.save_task({"id": report_id, "title": "周报", "goal": "写周报", "updatedAt": 0,
                              "artifacts": ["report.md"], "history": [reply("发布进度周报")]})
        started = asyncio.Event()

        async def chat(messages, tools):
            if not tools:
                route = json.loads(messages[-1]["content"])
                if route["input"] == "加个英文标题":
                    return routed("resume", id=report_id)
                return routed("new", title="计算", answer="56")
            self.assertEqual(messages[1]["content"], "发布进度周报")
            if not started.is_set():
                started.set()
                await asyncio.Future()
            return reply("Release Update")

        assistant = Assistant(self.store, chat)
        attempt = asyncio.create_task(assistant.send("加个英文标题", self.workspace))
        await asyncio.wait_for(started.wait(), 2)
        self.assertIsNone(await Assistant(Store(self.root), chat).send(None, self.workspace))
        attempt.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await attempt
        await assistant.send("7×8", self.workspace)
        reopened = Assistant(Store(self.root), chat)
        resumed = await reopened.send(None, self.workspace)
        self.assertEqual(resumed["task"]["id"], report_id)
        self.assertEqual(resumed["answer"], "Release Update")
        self.assertIsNone(await reopened.send(None, self.workspace))
        cancelled, = [events for events in self.traces() if events[-1]["status"] == "cancelled"]
        self.assertEqual((cancelled[-2]["event"], cancelled[-2]["status"]), ("model.finished", "cancelled"))
        recovered, = [events for events in self.traces() if events[0]["mode"] == "resume"]
        self.assertNotEqual(cancelled[0]["run_id"], recovered[0]["run_id"])
        self.assertEqual(cancelled[-1]["task_id"], recovered[-1]["task_id"])

    async def test_trace_records_model_error_on_the_step_and_run(self):
        async def chat(messages, tools):
            raise RuntimeError("provider unavailable")

        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            await Assistant(self.store, chat).send("read notes", self.workspace)
        events, = self.traces()
        model_end, run_end = events[-2:]
        self.assertEqual((model_end["event"], model_end["status"], model_end["step_id"]),
                         ("model.finished", "error", 1))
        self.assertEqual(model_end["error"], {"type": "RuntimeError", "message": "provider unavailable"})
        self.assertEqual((run_end["event"], run_end["status"]), ("run.finished", "error"))
        self.assertIsNone(model_end["usage"])
        self.assertIsNone(model_end["estimated_cost_usd"])

    async def test_queued_and_parallel_requests_keep_separate_histories(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def chat(messages, tools):
            self.assertTrue(tools)
            request, = [message["content"] for message in messages if message["role"] == "user"]
            if request == "写小说":
                started.set()
                await release.wait()
            return reply(request + "已完成")

        novel = self.store.enqueue("写小说", new_task=True)
        summary = self.store.enqueue("总结 README", new_task=True)
        reopened = Store(self.root)
        self.assertEqual(reopened.queued(), [novel, summary])
        assistant = Assistant(reopened, chat)
        never_scan = patch.object(reopened, "history", side_effect=AssertionError("unnecessary full scan"))
        with never_scan:
            novel_task = asyncio.create_task(assistant.send(novel, Workspace(self.root)))
            await asyncio.wait_for(started.wait(), 2)
        try:
            self.assertIsNone(await Assistant(self.store, chat).send(novel, Workspace(self.root)))
            self.assertEqual(reopened.queued(), [summary])
            await assistant.send(summary, Workspace(self.root))
            self.assertEqual([task["title"] for task in reopened.history()], ["总结 README"])
        finally:
            release.set()
            await novel_task
        histories = {task["title"]: [message["content"] for message in task["history"]]
                     for task in reopened.history()}
        self.assertEqual(histories, {"写小说": ["写小说", "写小说已完成"],
                                     "总结 README": ["总结 README", "总结 README已完成"]})

    async def test_tool_budget_executes_partial_batch_and_returns_an_answer(self):
        for name in ("first", "second", "skipped"):
            (self.root / name).write_text(name)

        async def chat(messages, tools):
            if not tools:
                self.assertTrue(any("tool-call budget is exhausted" in item["content"] for item in messages
                                    if item["role"] == "system"))
                self.assertEqual([item["content"] for item in messages if item["role"] == "tool"],
                                 ["first", "second"])
                self.assertEqual(len(messages[-2]["tool_calls"]), 1)
                return reply("Reviewed two files")
            if messages[-1]["role"] == "user":
                return reply(tool="read_file", path="first")
            batch = reply(tool="read_file", path="second")
            batch["tool_calls"].extend(reply(tool="read_file", path="skipped")["tool_calls"])
            return batch

        entry = self.store.enqueue("inspect", new_task=True)
        with patch.dict(os.environ, {"YCODE_MAX_TOOL_CALLS": "2"}):
            result = await Assistant(self.store, chat).send(entry, self.workspace)
        self.assertEqual(result["answer"], "Reviewed two files")
        events, = self.traces()
        budget = next(event for event in events if event["event"] == "tool.limit")
        self.assertEqual((budget["limit"], budget["skipped"]), (2, 1))
        self.assertEqual(events[-1]["status"], "ok")

    async def test_models_cannot_execute_tools_after_the_budget(self):
        async def chat(messages, tools):
            return reply(tool="list_files", path=".")

        with patch.dict(os.environ, {"YCODE_MAX_TOOL_CALLS": "1"}):
            with patch.object(self.workspace, "execute", wraps=self.workspace.execute) as execute:
                with self.assertRaisesRegex(ValueError, "budget was exhausted"):
                    await run_turn("inspect", chat, self.workspace)
                execute.assert_called_once_with("list_files", {"path": "."})

    def test_terminal_markdown_renders_tables_and_labelled_links(self):
        from prompt_toolkit.utils import get_cwidth

        answer = ("这是 **重点**。\n\n"
                  "| 日期 | 行程 | 住宿 |\n| --- | --- | --- |\n"
                  "| 第一天 | 抵达新千岁机场，然后搭车前往札幌 | 札幌 |\n\n"
                  "1. 查看 [tools.py:29](/tmp/project/tools.py:29)。\n\n"
                  "\x1b[2J")
        parts = markdown_fragments(answer, 48, hyperlinks=True)
        body = "".join(text for style, text in parts if style != "[ZeroWidthEscape]")
        hidden = "".join(text for style, text in parts if style == "[ZeroWidthEscape]")
        self.assertIn("重点", body)
        self.assertIn("札幌", body)
        self.assertIn("tools.py:29", body)
        self.assertNotIn("/tmp/project", body)
        self.assertNotIn("**", body)
        self.assertNotIn("| ---", body)
        self.assertNotIn("\x1b", body)
        self.assertTrue(all(get_cwidth(line) <= 48 for line in body.splitlines()))
        self.assertIn("file:///tmp/project/tools.py", hidden)

    async def test_edit_preview_uses_red_and_green_backgrounds_in_256_colors(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.data_structures import Size
        from prompt_toolkit.output import ColorDepth
        from prompt_toolkit.output.vt100 import Vt100_Output

        buffer = io.StringIO()
        output = Vt100_Output(buffer, lambda: Size(rows=24, columns=80), default_color_depth=ColorDepth.DEPTH_8_BIT)
        preview = "\nProposed change in \"note.txt\"\n--- a/note.txt\n+++ b/note.txt\n@@ -1 +1 @@\n-before\n+after"
        with create_app_session(output=output), patch.object(sys.stdout, "isatty", return_value=True):
            await show_preview("Ready for review.", preview)
        self.assertIn(";48;5;52m-before", buffer.getvalue())
        self.assertIn(";48;5;22m+after", buffer.getvalue())

    def test_edit_preview_shows_line_diff_with_limited_context(self):
        path = self.root / "demo.py"
        before = "# Distant line\n\nimport os\n\nasync def chat():\n    model = 'old'\n    return model\n"
        after = before.replace("'old'", "'新'")
        path.write_text(before)
        workspace = Workspace(self.root, True)
        workspace.execute("replace_text", {"path": path.name, "old_text": "'old'", "new_text": "'新'"})
        self.assertEqual(workspace.edit.after, after)
        preview = workspace.edit.preview()
        self.assertIn("\n--- a/demo.py\n+++ b/demo.py\n@@", preview)
        self.assertIn("\n async def chat():\n-    model = 'old'\n+    model = '新'\n     return model", preview)
        self.assertNotIn("Distant line", preview)
        self.assertEqual(path.read_text(), before)

        creation = Workspace(self.root, True)
        creation.execute("write_file", {"path": "plain.txt", "content": "text\x1b[2J"})
        preview = creation.edit.preview()
        self.assertIn("\n--- /dev/null\n+++ b/plain.txt", preview)
        self.assertIn(r"+text\u001b[2J", preview)
        self.assertIn(r"\ No newline at end of file", preview)

    def test_edits_require_approval_and_recheck_the_file(self):
        path = self.root / "note.txt"
        path.write_bytes(b"Title: before\r\nBody")
        args = {"path": "note.txt", "old_text": "before", "new_text": "after"}
        tools = Workspace(self.root, True)
        tools.execute("replace_text", args)
        self.assertEqual(path.read_bytes(), b"Title: before\r\nBody")
        tools.edit.apply()
        self.assertEqual(path.read_bytes(), b"Title: after\r\nBody")
        second = Workspace(self.root, True)
        second.execute("replace_text", {**args, "old_text": "after", "new_text": "latest"})
        path.write_bytes(b"External change")
        with self.assertRaisesRegex(ValueError, "The file changed"):
            second.edit.apply()
        self.assertEqual(path.read_bytes(), b"External change")
        (self.root / "outside").symlink_to(self.root.parent, target_is_directory=True)
        self.assertIn("outside the visible project", tools.execute("list_files", {"path": "outside"}))

    @unittest.skipUnless(os.name == "posix", "uses POSIX shell commands")
    async def test_background_command_logs_exit_and_can_be_stopped(self):
        jobs = Jobs(self.root)
        self.addAsyncCleanup(jobs.close)
        with patch.dict(os.environ, {"SHELL": "/bin/sh"}), contextlib.redirect_stdout(io.StringIO()):
            first = await jobs.start("printf sample; exit 7")
            await asyncio.wait_for(jobs.jobs[first].watcher, 2)
            second = await jobs.start("sleep 30")
            self.assertTrue(await asyncio.wait_for(jobs.stop(second), 2))
        self.assertEqual(jobs.jobs[first].path.read_text(), "sample")
        self.assertIn("[JOB 1] EXIT 7", jobs.status())
        self.assertIn("[JOB 2] STOPPED SIGTERM", jobs.status())

    async def test_one_shot_cli_uses_codex(self):
        result = CodexResult("Native output", "native-thread", [])
        with patch("core.cli.Path.cwd", return_value=self.root), patch.object(CodexAgent, "run", return_value=result) as run:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                await run_cli(False, "Read note.txt")
        self.assertEqual(output.getvalue(), "Native output\n")
        self.assertEqual(run.await_args.args[0], "Read note.txt")
        self.assertTrue(run.await_args.kwargs["ephemeral"])
        events, = self.traces()
        self.assertEqual(events[0]["mode"], "one_shot")

    async def test_tool_trace_records_errors_usage_and_cost(self):
        async def chat(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                response = reply(tool="read_file", path="missing.txt")
                response["tool_calls"] += reply(tool="read_file", path="note.txt")["tool_calls"]
            else:
                self.assertTrue(messages[-2]["content"].startswith("Tool error: "))
                response = reply(last["content"])
            return ModelReply(response, "mock", {"input_tokens": 25, "cached_input_tokens": 5, "output_tokens": 5}, "mock")

        (self.root / "note.txt").write_text("notes from the workspace", encoding="utf-8")
        with patch.dict(os.environ, {"YCODE_TOKEN_RATES_USD": '{"input":2,"cached_input":0.5,"output":4}'}):
            with Trace(self.root).run("Read note.txt", "test") as trace:
                answer, _ = await run_turn("Read note.txt", chat, self.workspace, trace=trace)
        self.assertEqual(answer, "notes from the workspace")
        events, = self.traces()
        self.assertEqual(len({event["run_id"] for event in events}), 1)
        model_ends = [event for event in events if event["event"] == "model.finished"]
        self.assertEqual([event["step_id"] for event in model_ends], [1, 2])
        self.assertEqual(model_ends[0]["usage"], {"input_tokens": 25, "cached_input_tokens": 5, "output_tokens": 5})
        self.assertEqual(model_ends[0]["estimated_cost_usd"], 0.0000625)
        self.assertEqual(model_ends[0]["model"], "mock")
        tool_starts = [event for event in events if event["event"] == "tool.started"]
        tool_ends = [event for event in events if event["event"] == "tool.finished"]
        self.assertEqual([event["tool_call_id"] for event in tool_starts], ["1.1", "1.2"])
        self.assertEqual([event["tool_call_id"] for event in tool_ends], ["1.1", "1.2"])
        self.assertEqual([event["status"] for event in tool_ends], ["error", "ok"])
        self.assertEqual(tool_starts[0]["arguments"], {"path": "missing.txt"})
        self.assertIn("missing.txt", tool_ends[0]["result"])
        self.assertEqual(tool_ends[1]["result"], "notes from the workspace")
        self.assertTrue(all(event["duration_ms"] >= 0 for event in tool_ends + model_ends))

    def test_codex_usage_reads_only_completion_event(self):
        events = (b'{"type":"turn.started"}\n'
                  b'{"type":"item.completed","item":{"type":"agent_message"}}\n'
                  b'{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":20,"output_tokens":5}}\n'
                  b'not JSON\n')
        self.assertEqual(codex_usage(events), {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 5})
        self.assertEqual(codex_usage(b'{"type":"turn.failed"}\n'), {})


if __name__ == "__main__":
    unittest.main()
