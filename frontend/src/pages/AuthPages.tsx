/**
 * Login and registration.
 *
 * TS concept: `z.infer<typeof schema>` derives the form's TypeScript type FROM the Zod runtime
 * schema, so validation rules and types can never drift apart. The rules mirror
 * backend/app/schemas/user.py (password 8-128 chars, never trimmed; full_name 1-200).
 */

import { useState, type ReactNode } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { BookOpenText, Network, Quote, Sparkles } from "lucide-react";
import { useAuth } from "@/auth/AuthProvider";
import { ErrorState } from "@/components/ErrorState";
import { Alert, Button, Field, Input } from "@/components/ui";
import { Logo } from "@/components/Logo";

const loginSchema = z.object({
  email: z.string().trim().email("Enter a valid email address."),
  password: z.string().min(1, "Enter your password."),
});
type LoginValues = z.infer<typeof loginSchema>;

const registerSchema = z
  .object({
    full_name: z.string().trim().max(200, "At most 200 characters.").optional(),
    email: z.string().trim().email("Enter a valid email address.").max(320),
    password: z.string().min(8, "At least 8 characters.").max(128, "At most 128 characters."),
    confirm: z.string(),
  })
  .refine((v) => v.password === v.confirm, { path: ["confirm"], message: "Passwords do not match." });
type RegisterValues = z.infer<typeof registerSchema>;

function AuthLayout({ title, subtitle, children, footer }: { title: string; subtitle: string; children: ReactNode; footer: ReactNode }) {
  return (
    <div className="grid min-h-full lg:grid-cols-[1.1fr_1fr]">
      <aside className="relative hidden overflow-hidden border-r border-line bg-surface lg:flex lg:flex-col lg:justify-between lg:p-12">
        <div className="pointer-events-none absolute -top-40 -left-40 h-[520px] w-[520px] rounded-full bg-accent/20 blur-3xl" />
        <Logo />
        <div className="relative max-w-md space-y-8">
          <h2 className="text-3xl leading-tight font-semibold tracking-tight">
            Read less. <span className="text-accent">Understand more.</span>
          </h2>
          <ul className="space-y-5 text-sm text-muted">
            <Feature icon={<BookOpenText className="h-4 w-4" />} title="Structured papers" text="GROBID-parsed sections, references and page-accurate chunks." />
            <Feature icon={<Network className="h-4 w-4" />} title="Hybrid retrieval" text="Semantic vectors and full-text keywords, fused with reciprocal rank fusion." />
            <Feature icon={<Quote className="h-4 w-4" />} title="Cited answers" text="Questions answered from your own library, every claim traced to a passage." />
          </ul>
        </div>
        <p className="relative text-xs text-subtle">SYNTHORA · research intelligence platform</p>
      </aside>
      <main className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <div className="mb-8 lg:hidden">
            <Logo />
          </div>
          <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
          <p className="mt-1 mb-6 text-sm text-muted">{subtitle}</p>
          {children}
          <div className="mt-6 text-center text-sm text-muted">{footer}</div>
        </div>
      </main>
    </div>
  );
}

function Feature({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <li className="flex gap-3">
      <div className="mt-0.5 rounded-md bg-accent-soft p-1.5 text-accent">{icon}</div>
      <div>
        <div className="font-medium text-fg">{title}</div>
        <div>{text}</div>
      </div>
    </li>
  );
}

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  // `location.state` is `unknown` in React Router: narrow it before use.
  const routeState = (location.state ?? {}) as { from?: string; reason?: string };
  const [error, setError] = useState<unknown>(null);
  const form = useForm<LoginValues>({ resolver: zodResolver(loginSchema), defaultValues: { email: "", password: "" } });

  const onSubmit = form.handleSubmit(async (values) => {
    setError(null);
    try {
      await login(values.email, values.password);
      navigate(routeState.from && routeState.from !== "/login" ? routeState.from : "/", { replace: true });
    } catch (err) {
      setError(err);
    }
  });

  return (
    <AuthLayout
      title="Welcome back"
      subtitle="Sign in to your research workspace."
      footer={
        <>
          New to SYNTHORA?{" "}
          <Link to="/register" className="font-medium text-accent hover:underline">
            Create an account
          </Link>
        </>
      }
    >
      {routeState.reason === "expired" && (
        <Alert tone="warn" className="mb-4" title="Session expired">
          Please sign in again.
        </Alert>
      )}
      <form onSubmit={onSubmit} className="space-y-4" noValidate>
        <Field label="Email" htmlFor="email" error={form.formState.errors.email?.message}>
          <Input id="email" type="email" autoComplete="email" autoFocus {...form.register("email")} />
        </Field>
        <Field label="Password" htmlFor="password" error={form.formState.errors.password?.message}>
          <Input id="password" type="password" autoComplete="current-password" {...form.register("password")} />
        </Field>
        {error !== null && <ErrorState error={error} />}
        <Button type="submit" className="w-full justify-center" loading={form.formState.isSubmitting}>
          Sign in
        </Button>
      </form>
    </AuthLayout>
  );
}

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [error, setError] = useState<unknown>(null);
  const form = useForm<RegisterValues>({
    resolver: zodResolver(registerSchema),
    defaultValues: { full_name: "", email: "", password: "", confirm: "" },
  });

  const onSubmit = form.handleSubmit(async (values) => {
    setError(null);
    try {
      const fullName = values.full_name?.trim();
      await register({ email: values.email, password: values.password, full_name: fullName ? fullName : null });
      navigate("/", { replace: true });
    } catch (err) {
      setError(err);
    }
  });

  const errors = form.formState.errors;
  return (
    <AuthLayout
      title="Create your account"
      subtitle="Start building a searchable, citable research library."
      footer={
        <>
          Already have an account?{" "}
          <Link to="/login" className="font-medium text-accent hover:underline">
            Sign in
          </Link>
        </>
      }
    >
      <form onSubmit={onSubmit} className="space-y-4" noValidate>
        <Field label="Full name (optional)" htmlFor="full_name" error={errors.full_name?.message}>
          <Input id="full_name" autoComplete="name" {...form.register("full_name")} />
        </Field>
        <Field label="Email" htmlFor="email" error={errors.email?.message}>
          <Input id="email" type="email" autoComplete="email" {...form.register("email")} />
        </Field>
        <Field label="Password" htmlFor="password" error={errors.password?.message} hint="8–128 characters. Spaces are allowed.">
          <Input id="password" type="password" autoComplete="new-password" {...form.register("password")} />
        </Field>
        <Field label="Confirm password" htmlFor="confirm" error={errors.confirm?.message}>
          <Input id="confirm" type="password" autoComplete="new-password" {...form.register("confirm")} />
        </Field>
        {error !== null && <ErrorState error={error} />}
        <Button type="submit" className="w-full justify-center" loading={form.formState.isSubmitting} icon={<Sparkles className="h-4 w-4" />}>
          Create account
        </Button>
      </form>
    </AuthLayout>
  );
}
