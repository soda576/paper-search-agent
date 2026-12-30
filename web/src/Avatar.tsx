export const avatarNames = ["圆框眼镜", "薄荷短发", "紫色贝雷帽", "橘色卷发"];

export function Avatar({ index }: { index: number }) {
  const cell = [0, 3, 5, 6][index] ?? 0;
  return <span className="portrait" aria-hidden="true"
    style={{ backgroundPosition: `${(cell % 4) * 100 / 3}% ${cell >= 4 ? 100 : 0}%` }} />;
}
