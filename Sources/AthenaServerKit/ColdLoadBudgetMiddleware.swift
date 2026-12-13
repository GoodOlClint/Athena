import AthenaCore
import Hummingbird

/// #290 — each request's cold-load waits share one `ColdLoadBudget`.
public struct ColdLoadBudgetMiddleware<Context: RequestContext>: RouterMiddleware {
    public init() {}

    public func handle(
        _ request: Request, context: Context,
        next: (Request, Context) async throws -> Response
    ) async throws -> Response {
        try await ColdLoadBudget.$current.withValue(ColdLoadBudget()) {
            try await next(request, context)
        }
    }
}
