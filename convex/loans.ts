import { query, mutation } from "./_generated/server";
import { v } from "convex/values";

// Create or update a loan application record
export const createLoan = mutation({
  args: {
    loanId: v.string(),
    clientName: v.string(),
    status: v.string(),
    cibilScore: v.number(),
    loanAmount: v.number(),
    loanTerm: v.number(),
    incomeAnnum: v.number(),
    bankAssetValue: v.number(),
    presetFolder: v.union(v.string(), v.null()),
  },
  handler: async (ctx, args) => {
    const existing = await ctx.db
      .query("loans")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .first();

    const timestamp = new Date().toISOString();

    if (existing) {
      await ctx.db.patch(existing._id, {
        clientName: args.clientName,
        status: args.status,
        cibilScore: args.cibilScore,
        loanAmount: args.loanAmount,
        loanTerm: args.loanTerm,
        incomeAnnum: args.incomeAnnum,
        bankAssetValue: args.bankAssetValue,
        presetFolder: args.presetFolder,
      });
      return existing._id;
    }

    return await ctx.db.insert("loans", {
      ...args,
      createdAt: timestamp,
    });
  },
});

// Retrieve a loan by loanId
export const getLoan = query({
  args: { loanId: v.string() },
  handler: async (ctx, args) => {
    return await ctx.db
      .query("loans")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .first();
  },
});

// List all loan applications ordered by newest
export const listLoans = query({
  args: {},
  handler: async (ctx) => {
    const loans = await ctx.db.query("loans").collect();
    return loans.reverse();
  },
});

// Update status of an application
export const updateLoanStatus = mutation({
  args: {
    loanId: v.string(),
    status: v.string(),
  },
  handler: async (ctx, args) => {
    const loan = await ctx.db
      .query("loans")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .first();

    if (loan) {
      await ctx.db.patch(loan._id, { status: args.status });
    }
  },
});
