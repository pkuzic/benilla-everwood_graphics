//! MONKEY (perf P4): the paint's draw key ([`UiScript::draw_key`]). Every write that can change
//! the draw list moves it; reads, same-value writes and idle ticks do not; and an unchanged key
//! always comes with an unchanged list.

use crate::script::UiScript;

use super::common::script;

const SCENE: &str = r#"
    K = CreateFrame("Frame", "KeyFrame", UIParent)
    K:SetPoint("CENTER", 0, 0); K:SetWidth(100); K:SetHeight(40)
    KT = K:CreateTexture("KeyTex", "ARTWORK")
    KT:SetAllPoints(K); KT:SetTexture(1, 0, 0, 1)
    KS = K:CreateFontString("KeyText", "OVERLAY")
    KS:SetFont("Fonts\\FRIZQT__.TTF", 12); KS:SetPoint("CENTER", 0, 0); KS:SetText("hello")
    KH = CreateFrame("Frame", "KeyHidden", UIParent)
    KH:Hide()
    KHT = K:CreateTexture("KeyHiddenTex", "ARTWORK")
    KHT:SetTexture(0, 1, 0, 1); KHT:SetAllPoints(K); KHT:Hide()
    KB = CreateFrame("StatusBar", "KeyBar", UIParent)
    KB:SetPoint("TOP", 0, 0); KB:SetWidth(100); KB:SetHeight(10)
    KB:SetStatusBarTexture("Interface\\TargetingFrame\\UI-StatusBar")
    KB:SetMinMaxValues(0, 100); KB:SetValue(50)
"#;

/// Settle the scene and draw once, as the paint does; the key read after.
fn draw(s: &mut UiScript) -> crate::script::DrawKey {
    s.resolve();
    let _ = s.extract();
    s.draw_key().expect("no stamp owed after a draw, no movie")
}

#[test]
fn an_unchanged_scene_keeps_its_key_and_its_list() {
    let mut s = script();
    s.run(SCENE).unwrap();
    s.tick(0.016);
    let k0 = draw(&mut s);
    let list = s.extract();
    // Idle ticks, reads, and writes of the value already there.
    for _ in 0..3 {
        s.tick(0.016);
    }
    s.run(
        r#"
        local _ = K:IsShown(), K:GetAlpha(), KS:GetText(), KT:IsShown(), K:GetWidth()
        KH:Hide(); KH:Hide(); K:Show(); KHT:Hide(); KT:Show()
        K:SetAlpha(1); K:SetFrameLevel(K:GetFrameLevel()); K:SetFrameStrata(K:GetFrameStrata())
    "#,
    )
    .unwrap();
    s.resolve();
    assert_eq!(s.draw_key(), Some(k0), "no write that draws anything");
    assert!(s.extract() == list, "and the list is the same");
    assert!(s.errors().is_empty(), "{:?}", s.errors());
}

#[test]
fn every_drawing_write_moves_the_key() {
    let mut s = script();
    s.run(SCENE).unwrap();
    s.tick(0.016);
    let mut k = draw(&mut s);
    for write in [
        "K:Hide()",
        "K:Show()",
        "K:SetAlpha(0.5)",
        "K:SetFrameLevel(7)",
        "K:SetFrameStrata('HIGH')",
        "K:SetWidth(120)",
        "K:ClearAllPoints() K:SetPoint('TOPLEFT', 10, -10)",
        "KT:Hide()",
        "KT:Show()",
        "KT:SetTexture(0, 0, 1, 1)",
        "KT:SetVertexColor(0.5, 0.5, 0.5)",
        "KT:SetTexCoord(0, 0.5, 0, 0.5)",
        "KT:SetAlpha(0.25)",
        "KS:SetText('world')",
        "KS:SetTextColor(1, 1, 0)",
        "KB:SetValue(75)",
        "KB:SetStatusBarColor(0, 1, 0)",
        "CreateFrame('Frame', 'KeyNew', UIParent)",
        "K:CreateTexture()",
    ] {
        s.run(write).unwrap();
        s.tick(0.016);
        let now = draw(&mut s);
        assert_ne!(now, k, "{write} moves the key");
        k = now;
    }
    assert!(s.errors().is_empty(), "{:?}", s.errors());
}

#[test]
fn an_equal_key_never_hides_a_changed_list() {
    // A churn of writes, each frame checking the claim the paint's skip rests on.
    let mut s = script();
    s.run(SCENE).unwrap();
    s.run(
        r#"
        N = 0
        K:SetScript("OnUpdate", function()
            N = N + 1
            local m = math.mod(N, 7)
            if m == 0 then KT:SetAlpha(math.mod(N, 3) / 3)
            elseif m == 1 then KH:Hide()
            elseif m == 2 then KS:SetText("n" .. math.mod(N, 4))
            elseif m == 3 then KB:SetValue(math.mod(N, 100))
            elseif m == 4 then K:SetAlpha(1)
            elseif m == 5 then KHT:Hide()
            end
        end)
    "#,
    )
    .unwrap();
    s.tick(0.016);
    let mut key = draw(&mut s);
    let mut list = s.extract();
    for _ in 0..40 {
        s.tick(0.016);
        s.resolve();
        let before = s.draw_key();
        let now = s.extract();
        if before == Some(key) {
            assert!(now == list, "an equal key with a changed list");
        }
        key = s.draw_key().unwrap();
        list = now;
    }
}
