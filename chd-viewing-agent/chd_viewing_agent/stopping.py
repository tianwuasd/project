# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 预算内早停与可恢复新增证据计数
class InformationGainTracker:
    def __init__(self, budget, state=None):
        self.budget = budget
        self.state = state or {"rounds": 0, "no_gain_rounds": 0, "seen": [], "gains": []}

    def observe(self, key, cache_hit=False, state_changed=False, advance_round=True):
        gain = int(not cache_hit and (key not in self.state["seen"] or state_changed))
        self.state["pending_round_gain"] = self.state.get("pending_round_gain", 0) + gain
        if advance_round:
            self.state["rounds"] += 1
            self.state["no_gain_rounds"] = 0 if self.state["pending_round_gain"] else self.state["no_gain_rounds"] + 1
            self.state["pending_round_gain"] = 0
        if key not in self.state["seen"]:
            self.state["seen"].append(key)
        self.state["gains"].append(gain)
        return gain

    def reason(self, tool_calls, model_calls=0, external=False):
        if tool_calls >= self.budget.max_tool_calls:
            return "max_tool_calls_reached"
        if self.state["rounds"] >= self.budget.max_rounds:
            return "max_rounds_reached"
        if external and model_calls >= self.budget.max_model_calls - 1:
            return "final_request_reserved"
        if self.state["rounds"] >= self.budget.min_rounds and self.state["no_gain_rounds"] >= self.budget.no_gain_patience:
            return "no_new_evidence"
        return None

    def accept_stop(self, reason):
        if reason != "no_more_useful_info" or self.state["rounds"] < self.budget.min_rounds:
            raise ValueError("主动早停需要完成最少核查轮次并声明no_more_useful_info")
        return reason
