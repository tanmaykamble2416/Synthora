import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { usersApi } from "@/api/endpoints";
import { useAuth, useCurrentUser } from "@/auth/AuthProvider";
import { ErrorState } from "@/components/ErrorState";
import { useToast } from "@/components/Toaster";
import { Button, Card, Field, Input, PageHeader } from "@/components/ui";
import { formatDate } from "@/lib/format";

const profileSchema = z.object({ full_name: z.string().trim().min(1, "Enter a name.").max(200) });
const passwordSchema = z
  .object({
    current_password: z.string().min(1, "Enter your current password."),
    password: z.string().min(8, "At least 8 characters.").max(128),
    confirm: z.string(),
  })
  .refine((v) => v.password === v.confirm, { path: ["confirm"], message: "Passwords do not match." });

export function SettingsPage() {
  const user = useCurrentUser();
  const { setUser } = useAuth();
  const { toast } = useToast();
  const [profileError, setProfileError] = useState<unknown>(null);
  const [passwordError, setPasswordError] = useState<unknown>(null);

  const profile = useForm<z.infer<typeof profileSchema>>({ resolver: zodResolver(profileSchema), defaultValues: { full_name: user.full_name ?? "" } });
  const pw = useForm<z.infer<typeof passwordSchema>>({ resolver: zodResolver(passwordSchema), defaultValues: { current_password: "", password: "", confirm: "" } });

  const saveProfile = profile.handleSubmit(async (v) => {
    setProfileError(null);
    try {
      setUser(await usersApi.update({ full_name: v.full_name }));
      toast("success", "Profile updated");
    } catch (err) {
      setProfileError(err);
    }
  });

  const savePassword = pw.handleSubmit(async (v) => {
    setPasswordError(null);
    try {
      setUser(await usersApi.update({ password: v.password, current_password: v.current_password }));
      pw.reset();
      toast("success", "Password changed");
    } catch (err) {
      setPasswordError(err);
    }
  });

  return (
    <>
      <PageHeader title="Account" description={`${user.email} · member since ${formatDate(user.created_at)}`} />
      <div className="grid max-w-3xl gap-6">
        <Card className="p-5">
          <h2 className="mb-4 text-sm font-semibold">Profile</h2>
          <form onSubmit={saveProfile} className="space-y-4" noValidate>
            <Field label="Full name" error={profile.formState.errors.full_name?.message}>
              <Input {...profile.register("full_name")} />
            </Field>
            {profileError !== null && <ErrorState error={profileError} />}
            <Button type="submit" loading={profile.formState.isSubmitting}>
              Save
            </Button>
          </form>
        </Card>
        <Card className="p-5">
          <h2 className="mb-4 text-sm font-semibold">Change password</h2>
          <form onSubmit={savePassword} className="space-y-4" noValidate>
            <Field label="Current password" error={pw.formState.errors.current_password?.message}>
              <Input type="password" autoComplete="current-password" {...pw.register("current_password")} />
            </Field>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="New password" error={pw.formState.errors.password?.message}>
                <Input type="password" autoComplete="new-password" {...pw.register("password")} />
              </Field>
              <Field label="Confirm new password" error={pw.formState.errors.confirm?.message}>
                <Input type="password" autoComplete="new-password" {...pw.register("confirm")} />
              </Field>
            </div>
            {passwordError !== null && <ErrorState error={passwordError} />}
            <Button type="submit" loading={pw.formState.isSubmitting}>
              Change password
            </Button>
          </form>
        </Card>
      </div>
    </>
  );
}
