import { query, mutation } from "./_generated/server";
import { v } from "convex/values";

export const logAuditEvent = mutation({
  args: {
    loanId: v.string(),
    action: v.string(),
    actor: v.string(),
    details: v.any(),
  },
  handler: async (ctx, args) => {
    const timestamp = new Date().toISOString();
    return await ctx.db.insert("audit_logs", {
      loanId: args.loanId,
      action: args.action,
      actor: args.actor,
      details: args.details,
      timestamp: timestamp,
    });
  },
});

export const getAuditTrail = query({
  args: { loanId: v.string() },
  handler: async (ctx, args) => {
    return await ctx.db
      .query("audit_logs")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .collect();
  },
});

export const listAllAuditLogs = query({
  args: {},
  handler: async (ctx) => {
    const logs = await ctx.db.query("audit_logs").collect();
    return logs.reverse();
  },
});
